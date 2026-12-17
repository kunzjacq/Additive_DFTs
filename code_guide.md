# Code guide

A map of the source tree, written from a read-through of the code. For the mathematics, see
[algorithms_description.md](algorithms_description.md). For usage, benchmarks and build instructions, see
[README.md](README.md).

## Build targets

Defined in `CMakeLists.txt` (C++20, C99, little-endian only; `-march=native` and LTO are on by
default).

| Target | Sources | Built with |
|---|---|---|
| `product_test` | `product_test.cpp`, `utils.cpp`, `libfft/mg.cpp`, `libfft/mg_fused.cpp` | GCC/Clang only; needs `gf2x` |
| `product_bench` | same source as `product_test`, compiled with `PRODUCT_BENCH` | GCC/Clang only; no `gf2x`, timings only |
| `fft_test` | `fft_test.cpp`, `utils.cpp`, `libfft/additive_fft.cpp`, `libfft/mg.cpp`, `libcantor/*.cpp` | GCC/Clang only |
| `cantor_basis_test` | `cantor_test.cpp`, `libcantor/*.cpp` | GCC/Clang only |

CMake options: `LTO` (default ON) and `USE_BOOST` (default OFF). With `USE_BOOST=ON`, CMake runs
`find_package(Boost 1.65)`, and if Boost is found, `defs.h` (generated from `defs.h.in`) defines
`Boost_FOUND`. That enables the 128 to 2048-bit word types in `include/cantor.h`. Without Boost,
`uint128_t` is `__uint128_t`.

`gf2x` is searched for in `<source>/lib` and in `$CUSTOM_LIBS/lib`. The vendored `include/gf2x.h`
is only the header.

Files not referenced by any target: `libfft/mateer_gao.cpp` (non-recursive tree-walk helpers
`DFTS` and `DFTS_incomplete_tree`), `libfft/mg_t.cpp` (includes a `mg_t.h` that does not exist,
so it cannot compile as is), `libfft/finite_field.c`, `libfft/utils.c`, and `include/finite_field.h`.
`include/mg_templates.h`, `include/mg.h`, `include/helpers.hpp` and the other headers are used.

## Concepts

- **Field and word type.** A field GF(2^n) is identified by its element type `word`
  (`uint8_t` to `uint64_t`, plus larger Boost types). `c_b_t<word>` (in `cantor.h`) holds the
  per-type constants: `n`, `word_logsize` (log2 n), and the helper types `half_type` and `log_type`.
- **Three bases.**
  - *beta*: the Cantor basis. Element i of the field is the sum of beta_k over the set bits k
    of i, so offsets and DFT points are plain integers.
  - *gamma*: a tower basis built from successive degree-2 extensions. This is where fast field
    multiplication lives.
  - *mult*: the polynomial basis 1, a, a^2, ... modulo a primitive polynomial. It is used for
    the PCLMULQDQ-based multiplication, `multiply_mult_repr`.
  - The `beta_to_gamma`, `beta_to_mult` and related conversions go between them.
- **Interleaving.** Most DFT routines take a `logstride` and process 2^logstride interleaved
  polynomials at once. This keeps the recursion shallow and each level's data contiguous.
- **Truncated DFTs.** Given a polynomial with at most 2^logsize coefficients, these compute only
  the first 2^logsize values (at an optional block offset). The Mateer-Gao recursion is templated
  on `s`, where 2^(2^s) bounds the block size.

## Directory layout

### `include/` and `libcantor/`: field construction

- `cantor.h` defines `cantor_basis_bare<word>` and `cantor_basis_full<word>`. `cantor_basis<word>`
  selects one of them: `full` for `uint8_t` and `uint16_t`, `bare` for everything else.
  - `full` builds the complete gamma multiplication table and offers reference products.
  - `bare` stores only gamma_i^2 and the beta_i, for large fields.
  - Both provide `multiply`, `square`, `inverse`, `trace` and the basis conversions.
  - The `*_mult_repr` methods (PCLMUL products in the mult basis) exist only in `bare`. The
    constructor builds everything, including the discrete-log tables.
- `libcantor/cantor_basis_bare.cpp` and `cantor_basis_full.cpp` implement these and contain the
  explicit template instantiations. `libcantor/helpers.cpp` and `include/helpers.hpp` hold bit
  utilities and linear-algebra helpers, with `_cppinteger` variants for Boost types.
- `cantor_test.cpp` checks the construction against hard-coded targets (a known 2048-bit value
  when Boost is available) and compares against reference products.

### `include/` and `libfft/`: the DFTs

- `additive_fft.h` and `libfft/additive_fft.cpp` define the class `additive_fft<word>`, the
  Von zur Gathen-Gerhard family:
  - `fft_direct` and `fft_direct_exp` evaluate naively and serve as references.
  - `additive_fft_ref_in_place` and `additive_fft_fast_in_place` are the full DFTs. The fast
    variant needs a buffer of 2^(m-2) words.
  - `additive_fft_rev_ref_in_place` and `additive_fft_rev_fast_in_place` are the inverses.
  - `vzgg_mateer_gao_combination` is for degree d much larger than the number of outputs 2^m. It
    first reduces by the m-th reductor sigma_m (which has few terms), then runs the truncated
    Mateer-Gao DFT.
  - `fold_polynomial` pre-reduces by X^(2^n - 1) - 1 when the degree reaches the multiplicative
    order.
  - `max_dft_size` is capped at min(40, n).
  - Euclidean division by the sparse sigma_i polynomials is in `gf2_extension_polynomials.h`
    (reference and optimized versions). `interleave.h` has in-place and buffered interleaving
    used by the fast variants.
- `decompose_taylor.h` holds the Taylor decomposition in base (x^tau - x), in recursive and
  iterative forms with `_reverse` counterparts. The `_alt` iterative variants are the ones the
  Mateer-Gao code calls.
- `mateer_gao.h` is the generic (any `word`) Mateer-Gao implementation. It is header-only
  templates.
  - `fft_aux_ref*` are the recursive kernels (full, truncated, offset, reverse, and `_mult`
    variants that work in the mult representation).
  - `fft_mateer`, `fft_mateer_truncated`, `fft_mateer_truncated_reverse` and the `_mult`
    versions are the entry points.
  - `fft_mateer_truncated_mult_smalldegree` is the small-degree-input optimization: it does one
    Taylor step, replicates the result and runs one smaller DFT per block.
  - `fft_mateer<word, s>` requires n <= 64 and s <= 5. The truncated entry points allow s <= 6.
- `polynomial_product.h` is a generic (any `word`) binary-polynomial product on top of
  `mateer_gao.h`. It is not used by any build target. The specialized one is below.

### The fast product (`mg.h`, `libfft/mg.cpp`, `mg_templates.h`)

This is what `product_test` benchmarks. It is specialized for GF(2^64) and uses PCLMULQDQ.

- The field is GF(2^64) with minimal polynomial x^64 + x^4 + x^3 + x + 1 (`product`,
  `product_batch`: four products per iteration).
- `init_beta_table()` derives the beta basis in the mult representation from a start value and
  the relation beta_i = beta_{i+1}^2 + beta_{i+1}, retrying until beta_0 = 1. It is called lazily
  by the product functions.
- Binary polynomials are cut into 32-bit chunks, each placed in a 64-bit word (`expand`). After
  the pointwise product and the inverse DFT, `contract` xors the overlapping halves back
  together. Both are little-endian only.
- `mg_core<s, logstride>` is the truncated forward DFT kernel. `mg_reverse_core` is its inverse.
  `mg_smalldegree<s>` is the forward DFT for inputs shorter than the output.
  `mg_smalldegree_with_buf<s>` does the same for the second operand and multiplies the result
  pointwise into the first operand's buffer.
- `mg_binary_polynomial_multiply` (out of place) and `mg_binary_polynomial_multiply_in_place`
  (result in `p1`, which must hold twice the result size rounded up to a power of 2) are the
  public entry points. `naive_product` is a PCLMUL schoolbook reference.
- Compile-time switch: `GRAY_CODE` (off) selects a Gray-code iteration order over the rows.

### The optimized variant (`mg_fused.h`, `libfft/mg_fused.cpp`)

A copy of `mg.cpp` in namespace `mg_fused`, with the following changes (the original is meant to stay
a 'pure' implementation).

- `mg_core`, `mg_reverse_core`, `mg_smalldegree` and `mg_smalldegree_with_buf` take a `cut` argument:
  0 (plain), 16 or 4. With `cut = 16` (`s == 3`, `logstride == 0`) or `cut = 4` (`s == 2`), the loop
  on rows is skipped in the forward and in the reverse DFT. `mg_cut_level` selects 16 if all DFTs
  have at least 2**5 values, else 4 if at least 2**3, else 0 (`-DMG_CUT_LEVEL=n` forces a level).
- Rows are 16 (or 4) coefficients in the monomial basis, to be evaluated on a coset a + GF(16) of the
  subfield GF(16) (the Cantor basis spans subfields: x**R - x vanishes on GF(R) for R = 2**(2**j)).
  DFT, pointwise product and inverse DFT on a row are therefore a product modulo
  x**R + x + c, c = a**R + a, which is `offsets_mult[log2 R]` in `mg_core` (and, for row q, c xor the
  beta image of q). `ring_rows` / `ring_mul` / `ring_mul2` compute these products with Karatsuba on
  unreduced 128-bit clmul results, then reduce (r_k = p_k + p_{k+R-1} + c p_{k+R}), two rows at once in
  a ymm register when `MG_USE_YMM_CLMUL` is defined.
- `product_batch` is replaced by `mg_ring_rows` when `cut != 0`.
- Taylor decompositions: `mg_core`, `mg_smalldegree`, `mg_smalldegree_with_buf` and `mg_reverse_core` call
  `mg_decompose_taylor_opt` and `mg_decompose_taylor_reverse_opt` (`include/mg_taylor_opt.h`) instead of the
  functions of `mg_templates.h`: two levels of the recursion are merged (8 additions of ranges, two of them in
  one loop), and rows of 8 and 16 words (t = 2, logstride = 0) are decomposed in AVX2 registers. Same results
  as the originals (`taylor_test` in `product_test.cpp`); 3 to 6% faster products at 2**18 bits and more.
  See `taylor_merge.md`.
- Base case: when the operands have at most 2**(`MG_FUSED_BASE_LOGN` (9)) 64-bit words, the two public functions
  call `base_product` instead (no DFT, no allocation): Karatsuba on carry-less products, on 128-bit digits (2 words)
  kept in vector registers (`mul_digit`: 3 clmuls, then `mul_digits<M>`, unrolled up to 8 digits, and `mul_digits_big`,
  recursive with `alloca`, above). Additions and shifts are by whole digits, which is what makes it faster than word
  by word Karatsuba (about 1.3x). The result words are written to the output directly (the result of the in-place
  function is written over `p1` after the operands were copied). Crossover with the DFT-based product, measured on
  a 5950X: the base case is 1.15x faster at 2**16 bits and 1.2x slower at 2**17. `-DMG_FUSED_BASE_LOGN=-1` disables it.
  Sizes are rounded up to a power of 2 (as in the DFT-based code), unlike gf2x which has code for many sizes; the
  organization (digits) was inspired by gf2x's small products, but the code is independent.
- Measured on a Ryzen 9 5950X, a row product is about 2x (R = 4, xmm) to 3.3x (R = 16, ymm, two rows)
  faster than the DFT chain, and slower for R = 256 (3.5x).

### Tests and utilities

- `include/mg_taylor_opt.h`: optimized Taylor decompositions used by the optimized variant (see above).
- `product_test.cpp` multiplies random polynomials of degree 2^(lsz-1) - 1. The sizes are given by the
  required option `--sizes` (for instance `8-19,25,30`). The gf2x comparison is done at all sizes, or only up
  to `--gf2x-max` (`gf2x_max_logsize`). Settings:
  `test_in_place_variant`, `test_naive_product`, `benchmark`, `min_time` (2 s, runs are timed
  by batches of at least `batch_min_time` = 1 ms) and `max_runs`. Exit code 0 means all comparisons passed. It requires the CPU flags AVX2, PCLMULQDQ,
  POPCNT and BMI1 (and VPCLMULQDQ, AVX512F and AVX512BW when the build targets them), and exits with code 2 otherwise.
  - `degree_test` first compares the in-place and out-of-place products of both variants with a naive product for all degrees d1 >= d2 up to 300, with minimal buffers and checking that the bits above the degree of the result are zero. It covers the operands of at most 64 bits and the degrees that are not of the form 2**k - 1.
- `fft_test.cpp` runs six tests, switchable through `run_tests[]`: VzGG DFT against direct
  evaluation, its reverse, truncated Mateer-Gao (and the VzGG/MG combination), the reverse
  truncated Mateer-Gao, Taylor decomposition, and DFT inversion. Top-of-file knobs: `word`
  (`uint32_t` or `uint64_t` only, because the mult-representation functions exist for those),
  `allocated_buf_size` (1 GB), `check_correctness`, `benchmark`, `full_mg_tests`,
  `full_dft_test_size_limit` and the `log_sz` list `{20, 24}`. It checks for SSE2 and
  PCLMULQDQ, plus AVX2, VPCLMULQDQ, AVX512F and AVX512BW when the build targets them.
- `utils.cpp` and `include/utils.h` provide CPUID feature detection (`cpu_features`) and
  printing and comparison helpers. `include/timer.h` is a small timer. `include/base.h` defines
  `restr` and `UNUSED`.

### Data files

`2026-12-results_in_place_128GB_4600.csv` holds the benchmark numbers of the README table (Ryzen 7
9800X3D with 128GB of RAM at 4600 MT/s: gf2x and optimized variant with the AVX-512 code path, from
`product_test`; an empty gf2x field means not run). `times.png` and `speed_ratio.png` are the plots
the README embeds, drawn from that CSV by `plot_results.py` (which also accepts an
`optimized_avx2` column, and takes the machine description for the titles as third argument).
`2026-12-results_in_place.csv` holds the numbers measured on the same machine with 64GB of RAM at
6400 MT/s (gf2x times from `benchmark.sh`, plain and optimized times from `product_bench`, each with
the AVX2 and the AVX-512 code paths). It and older results are described in
`other_benchmarks.md`: `2026-10-results_in_place.csv` (5950X, output of `benchmark.sh`) with its plots
`times_5950x.png` and `speed_ratio_5950x.png`, and `2020-10-results_not_in_place.csv` and
`2021-05-results_in_place.csv` (3900X; a `0` in the gf2x column means out of memory).

## Things to know

- **Memory use of the product.** A product whose result has 2^L bits uses a DFT buffer of 2^L / 4
  bytes, which is twice the result size. In-place, the second operand's expansion buffer is
  as large as the result. This matches the README's numbers.
- **Vector code paths.** When the build defines `__VPCLMULQDQ__` and `__AVX2__` (true with
  `-march=native` on Zen 3+ / Ice Lake+), `mg_templates.h` defines `MG_USE_YMM_CLMUL`, and
  `eval_degree1` and `product_batch` use 256-bit `_mm256_clmulepi64_epi128` (two products per
  instruction); `product_test` then also requires the CPU flag VPCLMULQDQ. Otherwise a 128-bit
  path is used. When the build also defines `__AVX512F__` and `__AVX512BW__` (`-march=native` on
  Zen 4+), `MG_USE_ZMM_CLMUL` is defined as well, unless `MG_NO_ZMM_CLMUL` is: `eval_degree1_new`
  (for logstride >= 3), `product_batch` and the row products of the optimized variant (`ring_mul4`,
  four rows per vector) then use 512-bit `_mm512_clmulepi64_epi128`, and `product_test` and
  `fft_test` also require AVX-512F and AVX-512BW. `eval_degree1_ref` is the original scalar-reduction version (select it with
  `MG_USE_REF_EVAL_DEGREE1`).
- **Reduction by table.** In the products, after `a*b` and `hi*minpoly`, the remaining 4-bit
  spill is reduced with a 16-entry `pshufb` table (`mg_lut128`) instead of a third clmul.
- **Row kernels.** `mg_row4_forward` / `mg_row4_reverse` (`libfft/mg.cpp`) handle the lowest
  recursion level (`s = 1`, `logstride = 0`, rows of 4 words) entirely in two registers.
  `-DMG_ROW4=0` disables them.
- **Large fields.** Truncated DFT loop indexes are `uint64_t`, so word types beyond 64 bits work
  for Cantor-basis construction but not reliably for DFTs.

## AVX-512

**Implemented** (macro `MG_USE_ZMM_CLMUL`, see "Vector code paths" above): candidate 1 below
(`eval_degree1_new` and `product_batch`, with the broadcast reduction table and `vpternlogq`,
helper `mg_reduce_pair512` in `mg_templates.h`) and the row products of candidate 3 (`ring_mul4`,
`kmul4` and `load_rows4` in `mg_fused.cpp`; `ring_rows` takes four rows at a time when there are
at least four). Tested on a Ryzen 7 9800X3D (Zen 5): same results as gf2x up to 2**27 bits for both
variants, `fft_test` passes. Against the 256-bit path, the optimized product is 1.42 to 1.46x faster
from 2**17 to 2**28 bits, and 1.14 to 1.2x from 2**32 on, where memory bandwidth limits it; the
plain product gains 1.1 to 1.23x. The other candidates (row kernels, base case, Taylor
decompositions, `expand` / `contract`) are not implemented. The notes below were written before
the implementation, from reading the code and from profiles of the 256-bit version.

**Expected gain depends on the CPU.** Zen 4 runs 512-bit instructions as two 256-bit halves, so
the raw `vpclmulqdq` throughput per bit would stay the same as with ymm; the gain would come from
fewer instructions, `vpternlogq` and 32 registers. Zen 5 and Intel server cores (Ice Lake and
later) have a better chance of a real speedup. On Skylake-X, 512-bit code can lower the clock.
Intel client cores since Alder Lake have no AVX-512.

**Candidates, most promising first**

1. `eval_degree1` and `product_batch` (`mg_templates.h`, `mg.cpp`, `mg_fused.cpp`) with
   `_mm512_clmulepi64_epi128`: four carry-less products per instruction, so 8 elements per
   vector instead of 4 in `eval_degree1`.
   - The 16-entry reduction table (`mg_lut128`) works unchanged: `vpshufb` operates per 128-bit
     lane, so the table is simply broadcast (needs AVX512BW).
   - `vpternlogq` (`_mm512_ternarylogic_epi64`) can merge the chained XORs (`e ^= xe`, `P ^= r`,
     `Q ^= P`, the final XOR of the reduction) into single instructions. It is also available on
     xmm/ymm with AVX512VL, so it would help the 256-bit path on CPUs that have it.
   - `eval_degree1` is bound by `pclmulqdq` throughput, but is only a part of the total time.
2. Row kernels (`mg_row4_*` and the 16-word row kernels of the optimized variant): 32 zmm
   registers let a 16-word row (two zmm) and the temporaries stay in registers with fewer
   spills than with 16 ymm registers.
3. Direct row products and base case of the optimized variant: they process two rows at once
   with ymm; four rows would fit in zmm. The Karatsuba on 128-bit digits could batch more digit
   products per instruction.
4. Taylor decompositions of rows of 8 and 16 words (`mg_taylor_opt.h`): a row of 8 words is one
   zmm, 16 words are two. `vpermq`, `vpermt2q`, `valignq` and mask registers would express the
   shift-and-XOR steps with fewer instructions than the AVX2 blends and permutes.
5. `expand` and `contract`: `_mm512_cvtepu32_epi64` and 512-bit permutes. Small part of the
   total time.

**How to add it.** A macro `MG_USE_ZMM_CLMUL`, defined in `mg_templates.h` next to
`MG_USE_YMM_CLMUL` when the build targets AVX512F, AVX512BW and VPCLMULQDQ, selecting the 512-bit
code; the 256-bit and 128-bit paths stay as fallbacks. The checks at startup in `product_test` and
`fft_test` would also have to require AVX512F and AVX512BW. Results should be compared with the
current paths (`product_test`'s checks against gf2x and the naive product), and timed with
`product_bench` / `benchmark.sh` on the target CPU.

**CPU detection.** `cpu_features` (`utils.cpp`) reads the AVX512F, AVX512BW and AVX512VL flags
from leaf 7 (EBX bits 16, 30 and 31), like the BMI, AVX2 and VPCLMULQDQ flags (`has_avx512bw` was
added; before, `has_avx512f` and `has_avx512vl` were wrongly read from the extended leaf
`0x80000001`). `product_test` and `fft_test` check AVX512F and AVX512BW when the build targets them; this was
tested on a Zen 5 CPU. Like for AVX2, support by the operating system (XCR0 through `xgetbv`) is
not checked.
