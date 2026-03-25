# TurboQuant for .NET

A C# port of the PyTorch implementation of [TurboQuant](https://arxiv.org/abs/2504.19874), Google's two-stage vector quantization algorithm for compressing LLM key-value caches.

## Structure
- `src/TurboQuant/`: Core implementation
- `tests/TurboQuant.Tests/`: Unit tests matching the reference Python implementation
- `benchmarks/TurboQuant.Benchmarks/`: Performance testing on the Sift1M dataset
