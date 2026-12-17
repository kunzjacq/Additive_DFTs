# Other benchmark results

The main results, for the optimized variant on an AMD Ryzen 7 9800X3D with 128GB of RAM at 4600 MT/s, are in the [README](README.md#product-computation-time-results). This file gives the results obtained on the same machine with 64GB of RAM at 6400 MT/s (optimized variant with the AVX2 and AVX-512 code paths, and plain variant), and on earlier machines. All of them are for products whose result has $2^u$ bits (polynomials of degree $2^{u-1} - 1$), in-place variant.

## Optimized variant on the AMD Ryzen 7 9800X3D with 64GB of RAM at 6400 MT/s (December 2026)

Before its RAM was extended to 128GB (four modules, at 4600 MT/s, see the [README](README.md#product-computation-time-results)), the 9800X3D had 64GB of DDR5 RAM (two modules) at 6400 MT/s. With that memory, the optimized variant was timed with the 512-bit `vpclmulqdq` code path (built with `-march=native`) and with the 256-bit one (labelled AVX2: the same code built with `-DMG_NO_ZMM_CLMUL`), with gf2x 1.3 and gcc 13.3, at commit 2075109. The raw numbers are in `2026-12-results_in_place.csv`. The gf2x times come from a run of the script `benchmark.sh`, in which the results of the plain variant were checked against gf2x at every size up to $2^{35}$, and those of the optimized variant up to $2^{25}$. The Mateer-Gao times come from runs of `product_bench` (one run for each variant and code path), which does not check the results; the results of the AVX-512 build were checked against gf2x separately with `product_test`, for both variants at every size up to $2^{27}$. gf2x was not run for $u = 36$ and $37$ (not enough memory).

|Output log2 size|gf2x (sec.)|optimized Mateer-Gao, AVX2 (sec.)|optimized Mateer-Gao, AVX-512 (sec.)|AVX-512 speedup (AVX2 time / AVX-512 time)|speed ratio (gf2x time / optimized AVX-512 time)|
|:----:|:----:|:----:|:----:|:----:|:----:|
|8| 4.481e-09| 4.663e-09| 4.513e-09| 1.03| 0.99|
|9| 7.051e-09| 1.168e-08| 1.169e-08| 1.00| 0.60|
|10| 1.526e-08| 2.202e-08| 2.2e-08| 1.00| 0.69|
|11| 6.508e-08| 4.733e-08| 4.71e-08| 1.00| 1.38|
|12| 1.993e-07| 1.507e-07| 1.489e-07| 1.01| 1.34|
|13| 5.612e-07| 4.443e-07| 4.444e-07| 1.00| 1.26|
|14| 1.727e-06| 1.344e-06| 1.344e-06| 1.00| 1.28|
|15| 5.506e-06| 4.074e-06| 4.073e-06| 1.00| 1.35|
|16| 1.592e-05| 1.228e-05| 1.228e-05| 1.00| 1.30|
|17| 4.671e-05| 3.673e-05| 2.584e-05| 1.42| 1.81|
|18| 0.0001276| 7.996e-05| 5.587e-05| 1.43| 2.28|
|19| 0.0003594| 0.0001728| 0.0001199| 1.44| 3.00|
|20| 0.0009074| 0.0003725| 0.0002557| 1.46| 3.55|
|21| 0.002256| 0.0008025| 0.0005496| 1.46| 4.10|
|22| 0.004549| 0.00172| 0.001177| 1.46| 3.87|
|23| 0.01026| 0.003716| 0.002554| 1.46| 4.02|
|24| 0.02471| 0.007868| 0.005403| 1.46| 4.57|
|25| 0.05034| 0.0167| 0.01147| 1.46| 4.39|
|26| 0.1224| 0.03536| 0.02433| 1.45| 5.03|
|27| 0.2496| 0.0745| 0.05129| 1.45| 4.87|
|28| 0.6028| 0.1638| 0.1154| 1.42| 5.22|
|29| 1.611| 0.3704| 0.277| 1.34| 5.81|
|30| 2.512| 0.8471| 0.6764| 1.25| 3.71|
|31| 6.556| 1.838| 1.499| 1.23| 4.37|
|32| 14.85| 4.089| 3.418| 1.20| 4.34|
|33| 58.86| 8.851| 7.537| 1.17| 7.81|
|34| 91.04| 19.1| 16.31| 1.17| 5.58|
|35| 388.2| 41.11| 35.58| 1.16| 10.91|
|36| not enough memory| 89.37| 77.89| 1.15| -|
|37| not enough memory| 194.9| 170.9| 1.14| -|

Up to $2^{16}$ bits, the optimized variant uses its base case, which has no 512-bit code: both builds have the same times. From $2^{17}$ to $2^{28}$ the 512-bit code makes the optimized variant 1.42 to 1.46 times faster. The gain then decreases with the size, to 1.2 at $2^{32}$ and 1.14 at $2^{37}$: at these sizes a growing part of the time is spent moving data between the memory and the CPU, which wider vectors do not speed up (the memory bandwidth of this CPU is about 64 GB/s for reads at 6400 MT/s, limited by the link between its single core chiplet and the memory controller).

## Plain variant on the AMD Ryzen 7 9800X3D (December 2026)

The plain variant (see [Plain variant](README.md#plain-variant) for its description) was timed on the same machine, with 64GB of RAM at 6400 MT/s (see the [previous section](#optimized-variant-on-the-amd-ryzen-7-9800x3d-with-64gb-of-ram-at-6400-mts-december-2026)), with `product_bench`, with the AVX2 and the AVX-512 code paths, at commit 2075109 (raw numbers in `2026-12-results_in_place.csv`). Its times are compared to those of the optimized variant below. The plain variant gains less from the 512-bit code than the optimized one (1.1 to 1.23 times faster from $2^{17}$ to $2^{28}$, 1.08 to 1.1 from $2^{33}$ on), because the row products of the optimized variant, which process four rows at once with 512-bit vectors, have no equivalent in it; at $2^{9}$ to $2^{11}$, its AVX-512 build is 2 to 6% slower.

|Output log2 size|plain Mateer-Gao, AVX2 (sec.)|plain Mateer-Gao, AVX-512 (sec.)|AVX-512 speedup of the plain variant|optimized Mateer-Gao, AVX-512 (sec.)|optimized is faster than plain (AVX-512) by a factor|
|:----:|:----:|:----:|:----:|:----:|:----:|
|8| 8.763e-08| 8.709e-08| 1.01| 4.513e-09| 19.30|
|9| 1.435e-07| 1.459e-07| 0.98| 1.169e-08| 12.49|
|10| 2.658e-07| 2.822e-07| 0.94| 2.2e-08| 12.83|
|11| 5.821e-07| 6.058e-07| 0.96| 4.71e-08| 12.86|
|12| 1.211e-06| 1.211e-06| 1.00| 1.489e-07| 8.13|
|13| 2.76e-06| 2.672e-06| 1.03| 4.444e-07| 6.01|
|14| 6.043e-06| 5.777e-06| 1.05| 1.344e-06| 4.30|
|15| 1.294e-05| 1.222e-05| 1.06| 4.073e-06| 3.00|
|16| 2.713e-05| 2.507e-05| 1.08| 1.228e-05| 2.04|
|17| 5.71e-05| 5.179e-05| 1.10| 2.584e-05| 2.00|
|18| 0.0001209| 0.0001078| 1.12| 5.587e-05| 1.93|
|19| 0.0002551| 0.0002241| 1.14| 0.0001199| 1.87|
|20| 0.0005417| 0.0004669| 1.16| 0.0002557| 1.83|
|21| 0.001142| 0.0009727| 1.17| 0.0005496| 1.77|
|22| 0.002405| 0.002026| 1.19| 0.001177| 1.72|
|23| 0.005092| 0.004266| 1.19| 0.002554| 1.67|
|24| 0.01063| 0.00882| 1.21| 0.005403| 1.63|
|25| 0.02225| 0.01832| 1.21| 0.01147| 1.60|
|26| 0.04651| 0.03808| 1.22| 0.02433| 1.56|
|27| 0.09676| 0.07879| 1.23| 0.05129| 1.54|
|28| 0.2083| 0.1722| 1.21| 0.1154| 1.49|
|29| 0.4622| 0.3933| 1.18| 0.277| 1.42|
|30| 1.036| 0.9096| 1.14| 0.6764| 1.34|
|31| 2.265| 2.021| 1.12| 1.499| 1.35|
|32| 4.862| 4.373| 1.11| 3.418| 1.28|
|33| 10.43| 9.483| 1.10| 7.537| 1.26|
|34| 22.36| 20.48| 1.09| 16.31| 1.26|
|35| 47.77| 44.01| 1.09| 35.58| 1.24|
|36| 103.5| 95.49| 1.08| 77.89| 1.23|
|37| 223.5| 205.6| 1.09| 170.9| 1.20|

## AMD Ryzen 9 5950X, 64GB of DDR4 RAM (October 2026)

Experiments on a PC with an AMD Ryzen 9 5950X CPU and 64GB of DDR4 RAM @1800MHz (3600 MT/s), with gf2x 1.3, are summarized below. Results are for the in-place product variant. The code, at commit 791be72, was compiled with gcc 13.3 using `-march=native` (which enables the 256-bit `vpclmulqdq` code path, AVX2, on this CPU). All figures, for both variants and for gf2x, come from one run of the script `benchmark.sh` (the raw numbers are in `2026-10-results_in_place.csv`). Each time is an average over repeated runs, which are timed in batches (a batch lasts at least 1 ms, and runs are repeated until 2 s have elapsed; for the largest sizes, this means a single run), as reading the clock takes about 25 ns, which is not negligible for the smallest sizes. The results of the plain variant are checked against gf2x at every size up to $2^{35}$, and those of the optimized variant up to $2^{25}$ only (`benchmark.sh` limits the comparison to save time). Above $2^{25}$, the results of the optimized variant were therefore not compared with gf2x's. gf2x was not run for $u = 36$ and $37$ (not enough memory); the in-place product of size $2^{36}$ needs 28 GiB and that of size $2^{37}$ needs 56 GiB (see the [memory requirements](README.md#memory-requirements)), which is close to the 64GB available.

|Output log2 size|gf2x (sec.)|optimized Mateer-Gao, AVX2 (sec.)|speed ratio (gf2x time / optimized time)|
|:----:|:----:|:----:|:----:|
|8| 6.451e-09| 6.497e-09| 0.99|
|9| 9.516e-09| 1.288e-08| 0.74|
|10| 2.016e-08| 2.417e-08| 0.83|
|11| 9.491e-08| 6.641e-08| 1.43|
|12| 2.795e-07| 1.999e-07| 1.40|
|13| 8.113e-07| 5.923e-07| 1.37|
|14| 2.503e-06| 1.778e-06| 1.41|
|15| 7.762e-06| 5.392e-06| 1.44|
|16| 2.282e-05| 1.632e-05| 1.40|
|17| 6.455e-05| 4.648e-05| 1.39|
|18| 0.0001793| 0.0001018| 1.76|
|19| 0.0004933| 0.0002203| 2.24|
|20| 0.001261| 0.0004674| 2.70|
|21| 0.003501| 0.001037| 3.38|
|22| 0.00715| 0.002186| 3.27|
|23| 0.01605| 0.004945| 3.25|
|24| 0.03914| 0.01044| 3.75|
|25| 0.08253| 0.02202| 3.75|
|26| 0.1965| 0.04765| 4.12|
|27| 0.3784| 0.1013| 3.74|
|28| 0.9347| 0.2442| 3.83|
|29| 2.497| 0.559| 4.47|
|30| 3.761| 1.234| 3.05|
|31| 9.937| 2.833| 3.51|
|32| 22.08| 6.355| 3.47|
|33| 87.75| 14.19| 6.18|
|34| 130.8| 31.47| 4.16|
|35| 572.3| 68.93| 8.30|
|36| not enough memory| 150.7| -|
|37| not enough memory| 329.1| -|

![Execution times on the 5950X](times_5950x.png)

![Speed ratio on the 5950X](speed_ratio_5950x.png)

The graphs also show the plain variant (grey dashed lines), described in the next section. The optimized variant is as fast as gf2x at $2^{8}$ bits and 1.2 to 1.35 times slower at $2^{9}$ and $2^{10}$, where gf2x uses hand-crafted code for each size. It is faster than gf2x from $2^{11}$ on: 1.4 times faster up to $2^{17}$, then 1.8 times at $2^{18}$, 2.2 times at $2^{19}$ and 2.7 times at $2^{20}$; from $2^{21}$ to $2^{35}$ it is 3 to 8 times faster. The gf2x times are irregular for large sizes (the ratio is 3.05 at $2^{30}$ and 6.18 at $2^{33}$, for instance); the Mateer-Gao times, on the other hand, grow regularly, by a factor of about 2.2 each time the size doubles. The product of size $2^{37}$ takes 329 s.

### Plain variant

The plain variant was timed in the same run as the tables above (see [Plain variant](README.md#plain-variant) for its description); its times are compared to those of the optimized variant below:

|Output log2 size|plain Mateer-Gao, AVX2 (sec.)|optimized Mateer-Gao, AVX2 (sec.)|optimized is faster than plain by a factor|
|:----:|:----:|:----:|:----:|
|8| 9.546e-08| 6.497e-09| 14.69|
|9| 1.716e-07| 1.288e-08| 13.33|
|10| 3.524e-07| 2.417e-08| 14.58|
|11| 7.439e-07| 6.641e-08| 11.20|
|12| 1.585e-06| 1.999e-07| 7.93|
|13| 3.357e-06| 5.923e-07| 5.67|
|14| 7.106e-06| 1.778e-06| 4.00|
|15| 1.55e-05| 5.392e-06| 2.87|
|16| 3.245e-05| 1.632e-05| 1.99|
|17| 6.849e-05| 4.648e-05| 1.47|
|18| 0.0001462| 0.0001018| 1.44|
|19| 0.0003095| 0.0002203| 1.40|
|20| 0.000659| 0.0004674| 1.41|
|21| 0.001402| 0.001037| 1.35|
|22| 0.002979| 0.002186| 1.36|
|23| 0.006423| 0.004945| 1.30|
|24| 0.01346| 0.01044| 1.29|
|25| 0.0281| 0.02202| 1.28|
|26| 0.059| 0.04765| 1.24|
|27| 0.1249| 0.1013| 1.23|
|28| 0.2987| 0.2442| 1.22|
|29| 0.6726| 0.559| 1.20|
|30| 1.466| 1.234| 1.19|
|31| 3.145| 2.833| 1.11|
|32| 7.037| 6.355| 1.11|
|33| 15.64| 14.19| 1.10|
|34| 34.7| 31.47| 1.10|
|35| 75.71| 68.93| 1.10|
|36| 169.4| 150.7| 1.12|
|37| 370.8| 329.1| 1.13|

## AMD Ryzen 9 3900X, plain variant (2021)

The first version of this benchmark, in 2021, was run on an AMD Ryzen 9 3900X PC with 64GB of RAM, with gf2x 1.3 and the plain variant as it was then, at commit f734e95 (in-place product). The raw numbers, for sizes $2^{10}$ and above, are in `2021-05-results_in_place.csv`; those for sizes $2^{16}$ and above are given below, next to the times of the plain variant on the 5950X with the AVX2 code path, at commit 791be72 (tables above). In the 2021 run, the clock was read after each run and the time is the average over the runs; this adds a few tens of nanoseconds to each run, which has no noticeable effect at these sizes.

|Output log2 size|gf2x (sec.)|plain Mateer-Gao, 3900X, commit f734e95 (sec.)|plain Mateer-Gao, AVX2, 5950X, commit 791be72 (sec.)|speedup of the plain variant|
|:----:|:----:|:----:|:----:|:----:|
|16| 2.809e-05| 7.078e-05| 3.245e-05| 2.18|
|17| 8.117e-05| 0.0001523| 6.849e-05| 2.22|
|18| 0.0002241| 0.0003287| 0.0001462| 2.25|
|19| 0.0006243| 0.0007025| 0.0003095| 2.27|
|20| 0.001921| 0.001496| 0.000659| 2.27|
|21| 0.003855| 0.003187| 0.001402| 2.27|
|22| 0.008008| 0.006811| 0.002979| 2.29|
|23| 0.01774| 0.01449| 0.006423| 2.26|
|24| 0.04493| 0.03036| 0.01346| 2.26|
|25| 0.09081| 0.06374| 0.0281| 2.27|
|26| 0.2167| 0.1359| 0.059| 2.30|
|27| 0.4348| 0.2925| 0.1249| 2.34|
|28| 1.039| 0.6303| 0.2987| 2.11|
|29| 2.66| 1.346| 0.6726| 2.00|
|30| 4.489| 2.859| 1.466| 1.95|
|31| 12.13| 5.99| 3.145| 1.90|
|32| 27.14| 12.66| 7.037| 1.80|
|33| 103.7| 26.93| 15.64| 1.72|
|34| 166.7| 57.22| 34.7| 1.65|
|35| 682.8| 120.1| 75.71| 1.59|
|36| not enough memory| 252| 169.4| 1.49|
|37| not enough memory| 533| 370.8| 1.44|

Beside the processor model change, the times of 2021 are worse than 2026 code, because of three optimizations of the plain variant since 2021. Overall, the plain Mateer-Gao product is $1.4$ to $2.3$ times faster than in 2021; the three optimizations together make it $1.7$ to $2.0$ times faster at sizes $2^{16}$ to $2^{30}$ (measured below), and the remaining factor, about $1.13$ to $1.17$ at these sizes, comes from the processor and from the other changes to the code. The three optimizations are:
- the reduction modulo the minimal polynomial of $\mathbb{F}_{2^{64}}$ which uses a 16-entry table (instruction `pshufb`) instead of a third carry-less multiplication (in the field product and in the evaluation of degree 1 polynomials); 
- the evaluation of degree 1 polynomials uses the 256-bit `vpclmulqdq` (two carry-less products per instruction) when the build targets it;
- the lowest level of the DFT (rows of 4 words) is computed by kernels that keep the row in registers (`MG_ROW4`). The speedup is about $2.2$ to $2.3$ for sizes $2^{16}$ to $2^{27}$ and decreases for larger sizes (to $1.4$ at $2^{37}$), where the last stages of the DFT weigh less.

### Gain of each optimization

The gain of each of the three optimizations was measured on the 5950X with the plain variant of commit c00830a (AVX2 code path), by timing builds in which that optimization alone is turned off: rows of 4 words with `-DMG_ROW4=0`, 256-bit `vpclmulqdq` with `-mno-vpclmulqdq`, and the table reduction with a temporary patch that restores the third carry-less multiplication (there is no switch for it). A last build has all three turned off. The results of all builds were checked against gf2x up to $2^{22}$. Each time is the best of two runs of `product_bench`, which differed by at most 3%. The table gives the time of the build with all optimizations, and how many times slower each other build is:

|Output log2 size|all optimizations (sec.)|without `MG_ROW4`|without `vpclmulqdq`|without table reduction|without all three|
|:----:|:----:|:----:|:----:|:----:|:----:|
|10| 3.623e-07| 1.38| 1.18| 1.15| 1.68|
|12| 1.584e-06| 1.44| 1.26| 1.17| 1.88|
|14| 7.187e-06| 1.38| 1.31| 1.19| 1.94|
|16| 3.355e-05| 1.30| 1.31| 1.19| 1.92|
|18| 0.0001508| 1.27| 1.35| 1.21| 1.96|
|20| 0.0006704| 1.25| 1.37| 1.22| 1.98|
|22| 0.003009| 1.22| 1.39| 1.23| 1.98|
|24| 0.01342| 1.21| 1.39| 1.23| 1.99|
|26| 0.05902| 1.18| 1.39| 1.23| 1.99|
|28| 0.3036| 1.14| 1.32| 1.18| 1.80|
|30| 1.497| 1.12| 1.25| 1.14| 1.72|

The row kernels give the largest gain for small sizes (about $1.4$), and their gain decreases with the size, as the lowest level of the DFT weighs less. The 256-bit `vpclmulqdq` gives the largest gain from $2^{17}$ on (about $1.4$ from $2^{21}$ to $2^{27}$), and the table reduction gives $1.15$ to $1.24$ at all sizes. The gains roughly multiply (at $2^{20}$, $1.25 \times 1.37 \times 1.22 = 2.09$, against $1.98$ with all three turned off). All of them decrease from $2^{28}$ on, where a growing part of the time is spent in memory transfers.
