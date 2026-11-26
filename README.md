# SalientQ

**W4A4 LLM quantization: AWQ-style scaling vs. mixed precision.**

Simulated low-bit quantization of **both weights and activations** in large language models, and a head-to-head comparison of two ways to keep accuracy at 4 bits:

- **Mixed precision** – find the few input channels that matter most (large mean activation) and leave them in full precision.
- **AWQ-style scaling** – instead of skipping channels, search per-layer, per-channel scales that shift quantization error away from the salient ones.

Everything runs on any Hugging Face causal LM; the reported results use **LLaMA-3-8B** evaluated by WikiText-2 perplexity.

<p align="center">
  <img src="assets/demo.gif" alt="Animated demo: quantizing one weight group to fewer and fewer bits, with and without protecting salient channels" width="85%">
</p>
<p align="center"><sub>One weight group with three outlier channels, quantized to 8→2 bits. Outliers stretch the min/max range of uniform quantization; protecting them keeps the remaining weights accurate. (<code>python make_demo.py</code>)</sub></p>

## Key results (LLaMA-3-8B, WikiText-2, FP perplexity = 5.91)

| Config | AWQ-style | Mixed (1%) |
|:--|:--:|:--:|
| W8A8 | 5.92 | 5.92 |
| W4A8 | 6.41 | **6.37** |
| W8A4 | **6.53** | 6.71 |
| W4A4 | **7.09** | 7.26 |

<p align="center"><img src="assets/bit_configs.png" width="75%" alt="Perplexity across bit configurations"></p>

**Takeaways**

- 8-bit weights *and* activations are essentially free (+0.005 perplexity).
- Activations are the harder part: dropping to 4 bits hurts more than 4-bit weights, and 3-bit activations collapse for both methods.
- AWQ-style scaling wins when activations are 4-bit; mixed precision is slightly better when activations stay at 8 bits or more.
- Mixed precision improves steadily as more channels are protected: keeping 64% of channels reaches 6.28 at W4A4.

### Activation bit-width (W4)

<p align="center"><img src="assets/activation_bits.png" alt="Activation bits vs perplexity"></p>

Perplexity is flat down to ~6 bits and then rises sharply below 5.

### Quantization group size (W4A4)

<p align="center"><img src="assets/group_size.png" alt="Group size vs perplexity"></p>

Smaller groups give each scale/zero-point fewer values to cover, so error falls monotonically (group 16 is nearly as good as FP activations at 6.3). Mixed precision benefits most from small groups.

### Fraction of channels protected (mixed precision, W4A4)

<p align="center"><img src="assets/salient_channels.png" width="60%" alt="Salient channel percentage vs perplexity"></p>

### What scales does AWQ choose?

<p align="center"><img src="assets/awq_scale_distribution.png" width="60%" alt="Histogram of AWQ scaling factors"></p>

Most channels get a scale near 1 (median 0.89), with a long tail of channels scaled up by 5× or more (max ≈ 148), these are the salient channels.

## How it works

All methods are *pseudo-quantization*: values are rounded to an n-bit grid then immediately de-quantized, so accuracy can be measured without low-bit kernels.

For a group of values with minimum β and maximum α:

```
scale = (α − β) / (2^n − 1)       zero = round(−β / scale)
q = clamp(round(x / scale) + zero, 0, 2^n − 1)
x̂ = (q − zero) · scale
```

1. **Calibration** – run ~256 short samples from the Pile validation set through the model and record mean |activation| per input channel of every linear layer.
2. **Mixed precision** – the top *p*% of channels by that statistic are restored to full precision in the weight matrix and in the incoming activations.
3. **AWQ-style** – for each layer, try `s = mean|x|^α` for α ∈ {0, 0.05, …, 0.95}; multiply weights by `s`, divide activations by `s` (function-preserving), and keep the α with the lowest output MSE after quantization.

## Project layout

```
quantization.py     quantization primitives and the four methods
utils.py            calibration data, activation statistics, perplexity
main.py             quantize one model and print perplexity
experiments.py      sweep one hyper-parameter and save JSON
plot_results.py     rebuild assets/*.png from results/*.json
make_demo.py        render assets/demo.gif (no model needed)
results/            recorded LLaMA-3-8B numbers
```

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Models such as LLaMA-3 are gated: run `huggingface-cli login` first. A GPU with ≥ 40 GB is recommended for 8B models in fp32.

## Usage

```bash
# Mixed precision, protect 1% of channels
python main.py --method mixed --model_name meta-llama/Meta-Llama-3-8B \
    --w_bits 4 --a_bits 4 --q_group_size 128 --salient_weight_p 1

# AWQ-style scale search
python main.py --method awq --model_name meta-llama/Meta-Llama-3-8B \
    --w_bits 4 --a_bits 4 --q_group_size 128

# Sweep the protected-channel percentage and save results
python experiments.py --method mixed --sweep salient --out results/salient_sweep.json
```

| Flag | Meaning | Default |
|:--|:--|:--|
| `--method` | `mixed`, `awq`, `awq_naive`, `naive_zeropoint` (weight-only baseline) | required |
| `--model_name` | any Hugging Face causal LM | required |
| `--w_bits` / `--a_bits` | weight / activation bit-width | 4 / 4 |
| `--q_group_size` | values sharing one scale and zero-point | 128 |
| `--salient_weight_p` | % of channels kept in full precision | 1 |
| `--scaling_factor` | constant scale for `awq_naive` | 1.0 |
| `--scales_out` | dump chosen AWQ scales to JSON | off |

Regenerate the figures and demo (needs only `numpy`, `matplotlib`, `pillow`):

```bash
python plot_results.py && python make_demo.py
```

## Notes and limitations

- Quantization is simulated, so there is no memory or latency gain measured here.
- Only perplexity is reported; downstream task accuracy is not evaluated.
- Results are for a single model (LLaMA-3-8B).
