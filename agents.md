# Port Goal

The goal is to port the TurboQuant python library (located in `.reference/`) to a modern .NET 10 library using modern C# features such as Tensors (`System.Numerics.Tensors`), SIMD, and modern memory management (`Span<T>`, `Memory<T>`).

The project will consist of:
1.  **A Base Library:** Implementing the core algorithms (Lloyd-Max quantization, TurboQuantMSE, TurboQuantProd, etc.).
2.  **A Unit Test Project:** Verifying the correctness of the C# implementation against the expected behavior (and ideally matching the results of the Python reference implementation).
3.  **A Benchmark Project:** Using an appropriate test dataset like Sift1M to benchmark the performance. It should include a downloader for the dataset.

Key components to port:
- `lloyd_max.py`: Generates the codebooks using numerical integration. We might precompute these or implement numerical integration in C#.
- `turboquant.py`: Core algorithms. Generating random rotation matrices (QR decomposition), QJL matrices, quantization, dequantization, and unbiased inner product computation.
- `compressors.py`: Fast asymmetric attention score computation.

Focus on performance and idiomatic modern C#.
