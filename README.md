# PAQ8PX – Experimental Lossless Data Compressor & Entropy Estimator

## About

**PAQ** is a family of experimental, high-end lossless data compression programs.
`paq8px` is one of the longest-running branches of PAQ, started by Jan Ondrus in 2009 with major contributions 
from Márcio Pais and Zoltán Gotthardt (see [Contribution Timeline](#timeline)).

`paq8px` consistently achieves state-of-the-art compression ratios on various data compression benchmarks (see [Benchmark Results](#benchmarks)).
This performance comes at the cost of speed and memory usage, which makes it impractical for production use or long-term storage.
However, it is particularly well-suited for file entropy estimation and as a reference for compression research.

For detailed history and ongoing development discussions, see the
[paq8px thread on encode.su](https://encode.su/threads/342-paq8px).

## Quick start

`paq8px` requires no installation. 

Get the latest binary for Windows (x64) from the [Releases](../../releases) page
or from the [paq8px thread on encode.su](https://encode.su/threads/342-paq8px),
or build it from source for your platform – see [below](#compile).

### Command line interface

`paq8px` does not include a graphical user interface (GUI). All operations are performed from the command line.

Open a terminal and run `paq8px` with the desired options to compress your file (such as `paq8px -8 file.txt`).  
Start with a small file – compression can take a long time.

Example output (on Windows):
```
c:\>paq8px.exe -8 file.txt
paq8px v218 (c) 2026, Matt Mahoney et al.

Creating archive file.txt.paq8px218 in single file mode...

Filename: file.txt (111261 bytes)
Block segmentation:
 0           | text             |    111261 bytes [0 - 111260]
-----------------------
Total input size     : 111261
Total archive size   : 19562

Time 17.12 sec, used 2205 MB (2312514422 bytes) of memory
```

> [!NOTE]
> The output archive extension is versioned (e.g., .paq8px218).

> [!NOTE]
> You can place the binary anywhere and reference inputs/outputs by path.

### Some examples

*Lowest:* Compress a file at level 1 (fastest mode):
```
paq8px.exe -1 filename_to_compress 
```

*Medium:* Compress a file at level 8 (balanced speed and compression ratio):
```
paq8px.exe -8 filename_to_compress 
```

*High:* Compress at the highest memory level (12) with LSTM modeling enabled (`L`): 
```
paq8px.exe -12L filename_to_compress 
```

*Maximum:* For maximum compression increase the number of LSTM layers to 5: 
```
paq8px.exe -12L -lstmlayers=5 filename_to_compress 
```
> [!WARNING]
> High memory options are memory-intensive. Make sure you have 32 GB+ RAM when compressing at level 12.

> [!WARNING]
> Compression with the LSTM model is extremely slow, especially when using more than the default two layers.

## Getting help

To view available options, run `paq8px` without arguments.
To view available options + detailed help pages, run `paq8px -help`.

<details>
<summary>Click to expand: full <code>paq8px</code> command-line help</summary>

```
paq8px v218 (c) 2026, Matt Mahoney et al.
Free under GPL, http://www.gnu.org/licenses/gpl.txt

Usage:
  to compress       ->   paq8px -LEVEL[FLAGS] [OPTIONS] INPUT [OUTPUT]
  to decompress     ->   paq8px -d INPUT.paq8px218 [OUTPUT]
  to test           ->   paq8px -t INPUT.paq8px218 [OUTPUT]
  to list contents  ->   paq8px -l INPUT.paq8px218

LEVEL:
  -1 -2 -3 -4          | Compress using less memory (583, 597, 626, 685 MB)
  -5 -6 -7 -8          | Use more memory (801, 1034, 1501, 2433 MB)
  -9 -10 -11 -12       | Use even more memory (4298, 7772, 14719, 24583 MB)
  -0                   | Segment and transform only, no compression
  -0L                  | Segment and transform then LSTM-only compression (alternative: -lstmonly)

FLAGS:
  L                    | Enable LSTM model (+24 MB per block type)
  S                    | Skip RGB color transform (images)
  B                    | Brute-force DEFLATE detection
  E                    | Pre-train x86/x64 model
  T                    | Pre-train text models (dictionary-based)

  Example: paq8px -8L file.txt   <- Level 8 + LSTM

Block detection control (compression-only):
  -forcebinary         | Force generic (binary) mode
  -forcetext           | Force text mode

LSTM-specific options:
  -lstmlayers=N        | Set the number of LSTM layers to N (1..5, default is 2)
  -savelstm:text FILE  | Save learned LSTM model weights after compression
  -loadlstm:text FILE  | Load LSTM model weights before compression/decompression

Misc options:
  -v                   | Verbose output
  -log FILE            | Append compression results with runtime to log file
  -simd MODE           | Override SIMD detection - expert only (NONE|SSE2|SSE3|SSE41|AVX2|AVX512|NEON)

Notes:
  INPUT may be FILE, PATH/FILE, or @FILELIST
  OUTPUT is optional: FILE, PATH, PATH/FILE
  The archive is created in the current folder with .paq8px218 extension if OUTPUT omitted
  FLAGS are case-insensitive and only needed for compression; they may appear in any order
  INPUT must precede OUTPUT; all other OPTIONS may appear anywhere

=============
Detailed Help
=============

---------------
 1. Compression
---------------

  Compression levels control the amount of memory used during both compression and decompression.
  Higher levels generally improve compression ratio at the cost of higher memory usage and slower speed.
  Specifying the compression level is needed only for compression - no need to specify it for decompression.
  Approximately the same amount of memory will be used during compression and decompression.

  The listed memory usage for each LEVEL (-1 = 583 MB .. -12 = 24583 MB) is typical/indicative for compressing binary
  files with no preprocessing. Actual memory use is lower for text files and higher when a preprocessing step
  (segmentation and transformations) requires temporary memory. When special file types are detected, special models
  (image, jpg, audio) will be used and thus will require extra RAM.

------------------
 2. Special Levels
------------------

  -0   Only block type detection (segmentation) and block transformations are performed.
       The data is copied (verbatim or transformed); no compression happens.
       This mode is similar to a preprocessing-only tool like precomp.
       Uses approximately 3-7 MB total.

  -0L  Uses only a single LSTM model for prediction, which is shared across all block types.
       Uses approximately 20-24 MB total RAM.
       Alternative: -lstmonly

---------------------
 3. Compression Flags
---------------------

  Compression flags are single-letter, case-insensitive, and appended directly to the level.
  They are valid only during compression. No need to specify them for decompression.

  L   Enable the LSTM (Long Short-Term Memory) model.
      Uses a fixed-size model, independent of compression level.

      At level -0L (also: -lstmonly) a single LSTM model is used for prediction for all detected block types.
      Block detection and segmentation are still performed, but no Context Mixing or Secondary Symbol
      Estimation (SSE) stage is used.

      At higher levels (-1L .. -12L) the LSTM model is included as a submodel in Context Mixing and its predictions
      are mixed with the other models.
      When special block types are detected, for each block type an individual LSTM model is created dynamically and
      used within that block type. Each such LSTM model adds approximately 24 MB to the total memory use.
      The LSTM model is not used for JPEG blocks.

  S   Skip RGB color transform for 24/32-bit images.
      Useful when the transform worsens compression.
      This flag has no effect when no image block types are detected.

  B   Enable brute-force DEFLATE stream detection.
      Slower but may improve detection of compressed streams.

  E   Pre-train the x86/x64 executable model.
      This option pre-trains the EXE model using the paq8px.exe binary itself.
      Archives created with a different paq8px.exe executable (even when built from the same source and build options)
      will differ. To decompress an archive created with -E, you must use the exact same executable that created it.

  T   Pre-train text-oriented models using a dictionary and expression list.
      The word list (english.dic) and expression list (english.exp) are used only to pre-train models before
      compression and they are not stored in the archive.
      You must have these same files available to decompress archives created with -T.

---------------------------
 4. Block Detection Control
---------------------------

  Block detection and segmentation always happen regardless of the memory level or other options - except when forced:

  -forcebinary

      Disable block detection; the whole file is considered as a single binary block and only the generic (binary)
      model set will be used.
      Useful when block detection produces false positives.

  -forcetext

      Disable block detection; consider the whole file as a single text block and use the text model set only.
      Useful when text data is misclassified as binary or fragments in a text file are incorrectly detected as some
      other block type.

-------------------------
 5. LSTM-Specific Options
-------------------------

  -lstmlayers=N

      Set the number of LSTM layers to N. Using more layers generally leads to better compression, but memory use
      will be higher (scales linearly with N) and compression time will be significantly slower. The default is N=2.

  -savelstm:text FILE

      Saves the LSTM model's learned parameters as a lossless snapshot to the specified file when compression finishes.
      Only the model used for text block(s) will be saved.
      It's not possible to save a snapshot from other block types. This is an experimental feature.

  -loadlstm:text FILE

      Loads the LSTM model's learned parameters from the specified file (which was saved earlier
      by the -savelstm:text option) before compression starts. The LSTM model will use this loaded
      snapshot to bootstrap its predictions.
      At levels -1L .. -12L only text blocks are affected.
      At level -0L all blocks are affected (because a single LSTM model is used for all block types).
      Critical: The same snapshot file MUST be used during decompression or the original content cannot be recovered.

----------------------
 6. Archive Operations
----------------------

  -d  Decompress an archive.
      In single-file mode the content is decompressed, the name of the output is the name of the archive without
      the .paq8px218 extension.
      In multi-file mode first the @LISTFILE is extracted then the rest of the files. Any required folders will
      be created recursively, all files will be extracted with their original names.
      If the output file or files already exist they will be overwritten.

      Example: to decompress file.txt to the current folder:
      paq8px -d file.txt.paq8px218

  -t  Test archive contents by decompressing to memory and comparing with the original data on-the-fly.
      If a file fails the test, the first mismatched position will be printed to screen.

      Example: to test archive contents:
      paq8px -t file.txt.paq8px218

  -l  List archive contents.
      Extracts and prints the embedded @FILELIST (if present).
      Applicable only to multi-file archives.

      Example: to list the file list (when the archive was created using @files):
      paq8px -l files.paq8px218

----------------------------------
 7. INPUT and OUTPUT Specification
----------------------------------

  INPUT may be:

  * A single file
  * A path/file
  * A [path/]@FILELIST

  In multi-file mode (i.e. when @FILELIST is provided) only file names, file contents and file sizes are stored
  in the archive. Timestamps, permissions, attributes or any other metadata are not preserved unless stored
  separately and manually by the user in the FILELIST.

  OUTPUT is optional:

    For compression:

    * If omitted, the archive is created in the current directory.
      The name of the archive: INPUT + paq8px218 extension appended.
    * If a filename is given, it is used as the archive name.
    * If a directory is given, the archive is created inside it.
    * If the archive file already exists, it will be overwritten.

    For decompression:

    * If an output filename is not provided, the output will be named the same as the archive without
      the paq8px218 extension.
    * If a filename is given, it is used as the output name.
    * If a directory is given, the restored file will be created inside it (the directory must exist).
    * If the output file(s) already exist, they will be overwritten.

  Examples:

  To create data.txt.paq8px218 in current directory:
  paq8px -8 data.txt

  To create archive.paq8px218 in current directory:
  paq8px -8 data.txt archive.paq8px218

  To create data.txt.paq8px218 in results/ directory:
  paq8px -8 data.txt results/

---------------------------------
 8. @FILELIST Format and Behavior
---------------------------------

  When a @FILELIST is provided, the FILELIST file itself is compressed as the first file in the archive and
  automatically extracted during decompression.

  The FILELIST is a tab-separated text file with this structure:

    Column 1:  Filenames and optional relative paths (required, used by compressor)
    Column 2+: Arbitrary metadata - timestamps, ownership, etc. (optional, preserved but ignored)

    First line: Header (preserved but ignored during processing the file list)

  Only the first column is used by the compressor and decompressor.
  All other columns are preserved but ignored.
  Paths must be relative to the FILELIST location.

  Using this mechanism allows full restoration of file metadata with third-party tools after decompression.


-------------------------
 9. Miscellaneous Options
-------------------------

  -v

    Enable verbose output.

  -log FILE

    Append compression results to a tab-separated log file.
    Logging applies only to compression.

  -simd MODE

    Normally, the highest usable SIMD instruction set is detected and used automatically.

    - for the CM mixer - supported: SSE2, AVX2, AVX512, ARM NEON
    - for neural network operations in the LSTM model - supported: SSE2, AVX2, AVX512
    - for the LMS and OLS predictors (used mainly in image and audio models) - supported: SSE3.
    - for the SimilarityModel: AVX2, SSE41.

    This option overrides the detected SIMD instruction set. Intended for expert use and benchmarking.
    Supported values (case-insensitive):
       NONE
       SSE2, SSE3, SSE41, AVX2, AVX512 (on x64)
       NEON (on ARM)

    Note, that when paq8px is compiled for a specific CPU architecture, the compiler may automatically
    vectorize some parts of the code. While selecting 'NONE' disables all manually optimized SIMD
    implementations, the remaining scalar code may still be auto-vectorized by the compiler and
    therefore may not be entirely free of vector instructions.

----------------------
 10. Argument Ordering
----------------------

  Command-line arguments may appear in any order with the following exception:
  INPUT must always precede OUTPUT.

  Example: the following two are equivalent:

    paq8px -v -simd sse2 enwik8 -log results.txt output/ -8
    paq8px -8 enwik8 -log results.txt output/ -v -simd sse2

  Further examples:

    paq8px -8 file.txt         | Compress using ~2.3 GB RAM
    paq8px -12L enwik8         | Compress 'enwik8' with maximum compression (~29 GB RAM), use the LSTM model as well
    paq8px -4 image.jpg        | Compress the 'image.jpg' file - using less memory, even faster
    paq8px -8b b64sample.xml   | Compress 'b64sample.xml' faster and using less memory
                                 Put more effort into finding and transforming DEFLATE blocks
    paq8px -8s rafale.bmp      | Compress the 'rafale.bmp' image file
                                 Skip color transform - this file compresses better without it
```
</details>

## Compatibility & archive basics

A `paq8px` archive stores one or more files in a highly compressed format.

> [!NOTE]
> Files and archives larger than 2 GB are not supported.

> [!NOTE]
> `paq8px` archives are not compatible across different `paq8px` releases (past or future).

> [!NOTE]
> A `paq8px` archive may contain multiple files, but once created, you cannot add to or remove files from the archive.

### How to recognize it

The file extension reflects the exact `paq8px` version that created it (e.g., `.paq8px218`).  
You can also check the header: if the first bytes are "paq8px", the file is likely a `paq8px` archive.  
Exact version information cannot be inferred from the archive content: the archive header does not encode the specific `paq8px` version used. Only the file extension reflects the version.

### Single file vs multiple file modes

In **single-file mode**, only file contents are stored – no paths, names, timestamps, attributes, permissions, or other metadata.

In **multi-file mode**, you may preserve such metadata via the @FILELIST mechanism (see the help screen for details).

### Notes on pre-training

> [!WARNING]  
> Archives made with pre-training-like options (`-E`, `-T`, `-R`) are fragile - decompression requires the same binary and/or external files.

1. **The exe pre-training (`-E`)**  
This option pre-trains the EXE model using the paq8px.exe binary itself.  
Archives created with a different paq8px.exe binary (even when built from the same source and build options) will differ.  
To decompress an archive created with `-E`, you must use the exact same executable that created it.

2. **Text pre-training (`-T`)**  
The word list (`english.dic`) and expression list (`english.exp`) are used only to pre-train models before compression and they are not stored in the archive.  
You must have these same files available to decompress archives created with `-T`.

3. **LSTM pre-trained weight repositories (`-R`)**  
If you use pre-trained LSTM repositories, ensure the same RNN weight files (`english.rnn`, `x86_64.rnn`) are available during decompression.

> [!WARNING]  
> The LSTM repositories are temporarily unavailable in the latest release due to the refactoring of the model.
> The latest version supporting this feature was v209.

<a id="compile"></a>
## How to compile

Building `paq8px` requires a `C++17` capable `C++` compiler:  
[https://en.cppreference.com/w/cpp/compiler_support#cpp17](https://en.cppreference.com/w/cpp/compiler_support#cpp17)

**Windows:**  
On Windows, you can download a prebuilt executable instead of compiling it yourself.  
Just grab the executable from the [latest release](/releases/latest), or alternatively from one of the release announcement posts in the [paq8px thread](https://encode.su/threads/342-paq8px/) on the encode.su forum.  
If you would like to build an executable yourself you may use the Visual Studio solution file or in case of Mingw-w64 see the `build-mingw-w64-generic-publish.cmd` batch file in the build subfolder.

**Linux/macOS:**  
The ./build folder already contains helper scripts.  
You may use the following commands to build with cmake:

```
sudo apt-get install build-essential zlib1g-dev cmake make
cd build
./build-linux-with-cmake.sh
```

### Testing in a Linux VM

- Get a Linux VM (such as Lubuntu 25.04 Plucky Puffin)
- Install the required compilers and tools with the following commands:

```
sudo apt update
sudo apt install gcc clang gcc-aarch64-linux-gnu g++-aarch64-linux-gnu build-essential cmake zlib1g-dev
```

Sample build scripts are provided in the build/ folder:
- `build/build-linux-with-cmake.sh`
- `build/build-linux-with-gcc.sh`
- `build/build-linux-with-clang.sh`
- `build/build-linux-cross-compile-aarch64.sh`

### Tested toolchains

The following compiler/OS combinations have been tested successfully:

| Version | OS                             | Compiler/IDE                                                  |
|---------|--------------------------------|---------------------------------------------------------------|
| v217    | Windows                        | Visual Studio 2022 Community Edition 17.14.14                 |
| v217    | Windows                        | Microsoft (R) C/C++ Optimizing Compiler Version 19.44.35216   |
| v217    | Windows                        | MinGW-w64 13.0.0 (gcc-15.2.0)                                 |
| v215    | Lubuntu 25.04 Plucky Puffin    | gcc (Ubuntu 14.2.0-19ubuntu2) 14.2.0                          |
| v215    | Lubuntu 25.04 Plucky Puffin    | Ubuntu clang version 20.1.2 (0ubuntu1), Target: x86_64-pc-linux-gnu |
| v215    | Lubuntu 25.04 Plucky Puffin    | aarch64-linux-gnu-gcc (Ubuntu 14.2.0-19ubuntu2) 14.2.0        |

Other modern C++17 compilers may also work but are not routinely tested.

> [!NOTE]
> We build and test 64-bit releases. 32-bit releases are seldom built or tested.  
> A known limitation of 32-bit releases is the 2 GB memory barrier. As a consequence, compression and decompression with 32-bit releases may not work ("out of memory") on level 8 and above.

## Release checklist

When you make a new release:

- Please update the version number in the "Versioning" section in the `paq8px.cpp` source file.
- Please append a short description of your modifications to the [CHANGELOG](CHANGELOG) file.
- Please carry out some sanity checks. Run these tests with asserts on (remove the `NDEBUG` preprocessor directive).
- Please verify if paq8px can be properly built on different platforms (i.e. test all the build scripts) when necessary
- Update the help screen when affected (when options or memory use changed)
- Update README.md, especially the Benchmark results.

### References

- Get Visual Studio 2022 Community Edition from: [https://visualstudio.microsoft.com/vs/community/](https://visualstudio.microsoft.com/vs/community/)
- Get MinGW-w64 for Windows from: [https://winlibs.com/](https://winlibs.com/)
- zlib source files in the zlib folder originate from: [https://github.com/madler/zlib](https://github.com/madler/zlib)
- Get Lubuntu 25.04 Plucky Puffin for testing the build from: [https://www.osboxes.org/lubuntu/](https://www.osboxes.org/lubuntu/)

## Statistical Compression and Context Mixing

`paq8px` belongs to the family of **statistical compressors**, more specifically to the class of **Context Mixing (CM)** compressors.

Statistical compressors estimate the probability of symbols in upcoming data based on previously processed input.  
These probabilities are then encoded using an entropy coder (typically arithmetic coding or range coding) to produce the compressed bitstream.

### Context Mixing

Unlike compressors that rely primarily on a single dominant context model or a strict context hierarchy (such as many PPM, DMC, or CTW implementations), Context Mixing combines predictions from many models simultaneously.

Each model specializes in recognizing different structures or patterns in the input data.  
A so-called `mixer` combines their predictions into a single probability estimate for the next bit.

This ensemble-style approach is computationally expensive: compression proceeds bit-by-bit and requires evaluating many models for every processed symbol.  
The trade-off is significantly higher compression ratios at the cost of speed and memory usage.

### Fast CM vs Extreme CM

Some Context Mixing compressors prioritize speed by using fewer contexts or switching to byte-oriented processing when prediction confidence is high.
These are often referred to as `fast CM` compressors.
A notable example is [MCM](https://github.com/mathieuchartier/mcm).

`paq8px`, like most PAQ-derived compressors, instead pursues extreme compression, sacrificing runtime and memory efficiency to achieve the highest possible compression ratio.

Well-known compressors in this category include:
- `paq8px`
- `paq8pxd`
- `cmix`

## How it works

`paq8px` compresses files **bit by bit** using a technique called **Context Mixing** (CM).
Multiple models make probabilistic predictions for the next bit, and a mixer with three layers combines them into a single,
more accurate probability estimate, which is then encoded with an arithmetic coder.

This approach is computationally intensive but highly adaptive, making `paq8px` especially effective
for **entropy estimation**, **compressibility testing** and **research** purposes.

<a id="benchmarks"></a>
## Benchmark results

Benchmark results are provided on various corpora for comparison with other compressors and/or previous versions.  
Rankings are based solely on compression ratio, not speed or memory usage. They are intended to show reference compressed sizes achieved on these datasets.  
Results are drawn from official listings where available, or from community testing when benchmarks are no longer maintained.  
Note: paq8px was executed on the benchmark files typically with options -8 or -9 for medium and -12L, -12LT for higher compression ratio. The most extreme option was not tested (-12L with -lstmlayers=5).  
Results last verified: December 10, 2026.

Summary:

| Corpus / Benchmark                               | Version | Rank |
|:-------------------------------------------------|:--------|-----:|
| Calgary                                          | v218    |  #1  |
| Canterbury                                       | v218    |  #1  |
| Silesia                                          | v218    |  #1  |
| RareWares test samples (16-bit stereo audio)     | v217    |  --  |
| Kodak Lossless True Color Image Suite            | v217    |  #1  |
| ImgInfo RGB test set                             | v216    |  #1  |
| Lossless Photo Compression Benchmark (LPCB)      | v216    |  #1  |
| Large Text Compression Benchmark (LTCB)          | v206    | #20  |
| Darek's corpus (DBA)                             | v216    |  #1  |
| Maximumcompression benchmark                     | v218    |  #1  |
| SuperCompression.org Archivers Chart             | v208fix1|  #1  |
| fenwik9 benchmark by Sportman                    | v210    |  #1  |
| World English Bible benchmark by Sportman        | v208fix1|  #1  |

For the Calgary, Canterbury, Silesia and MaximumCompression benchmarks, see `paq8px` evolution up to paq8px_v216, run by Darek in his [post in the paq8px thread](https://encode.su/threads/342-paq8px?p=88359&viewfull=1#post88359)

### Calgary corpus

The Calgary corpus does not have an official maintained ranking, and most published results do not include modern experimental compressors.

Below are compressed sizes under various options, compared to `cmix v21` as reference.


| File                             |  (v218) -8 | (v218) -12L |(v218) -12LT |(v209) -12RT | cmix v21 (pure) | cmix v21 (with dict) |
|:---------------------------------|-----------:|------------:|------------:|------------:|----------------:|---------------------:|
| bib                              |      19562 |       19506 |       17459 |       17376 |           19746 |                17180 |
| book1                            |     182747 |      181084 |      175282 |      163431 |          182429 |               173709 |
| book2                            |     113384 |      112685 |      108365 |      106668 |          113286 |               105918 |
| geo                              |      41980 |       41774 |       41785 |       42367 |           42651 |                42760 |
| news                             |      82693 |       82386 |       78201 |       77166 |           82869 |                76389 |
| obj1                             |       6972 |        6905 |        6759 |        6892 |            7154 |                 7053 |
| obj2                             |      40350 |       39533 |       39216 |       39950 |           40380 |                40139 |
| paper1                           |      12326 |       12290 |       11019 |       10749 |           12449 |                10831 |
| paper2                           |      19521 |       19451 |       17450 |       16589 |           19636 |                17169 |
| pic                              |      16907 |       16908 |       16908 |       19677 |           21487 |                21883 |
| progc                            |       8796 |        8744 |        8141 |        8189 |            8900 |                 8193 |
| progl                            |       9373 |        9330 |        8749 |        8864 |            9524 |                 8788 |
| progp                            |       6263 |        6209 |        5972 |        6097 |            6395 |                 6126 |
| trans                            |      10954 |       10919 |       10024 |       10045 |           10822 |                 9990 |
|**Total compressed size**         |**571'828** | **567'724** | **545'330** | **534'060** |     **577'728** |          **546'128** |
|**Compression time (approx. sec)**|    **286** |     **785** |    **1132** |    **1567** |        **3746** |              **n/a** |

With fair options (`-12L`), `paq8px v218` surpasses `cmix v21` (pure, with no dictionary pre-processing).  
With external data (v209 `-12RT` vs `cmix v21` with dictionary preprocessing), results surpass cmix even more, but these should be excluded for fairness (see [Benchmarking Notes](#benchmarking-notes)).

At the time of writing, `paq8px v218` likely ranks #1 on the Calgary corpus.

### Canterbury corpus

The same general notes apply to the Canterbury corpus as to the Calgary corpus.  

Below are compressed sizes under various options, compared to `cmix v21`.

| File                             | (v218) -8 |(v218) -12L |(v218) -12LT | (v209) -12RT | cmix v21 (pure) | cmix v21 (with dict) |
|:---------------------------------|----------:|-----------:|------------:|-------------:|----------------:|---------------------:|
| alice29.txt                      |     32750 |      32612 |       30897 |        28317 |           33360 |                31076 |
| asyoulik.txt                     |     31450 |      31371 |       29555 |        28062 |           31665 |                29434 |
| cp.html                          |      5386 |       5377 |        4723 |         4720 |            5478 |                 4746 |
| fields.c                         |      2011 |       2003 |        1841 |         1848 |            2087 |                 1909 |
| grammar.lsp                      |       850 |        852 |         738 |          732 |             874 |                  771 |
| kennedy.xls                      |      8033 |       7661 |        7656 |         7972 |            7926 |                 7955 |
| lcet10.txt                       |     78880 |      78576 |       74408 |        72594 |           79550 |                73365 |
| plrabn12.txt                     |    117267 |     116527 |      112386 |       108648 |          116984 |               112263 |
| ptt5                             |     16907 |      16908 |       16908 |        19677 |           21487 |                21883 |
| sum                              |      6633 |       6611 |        6471 |         6679 |            6968 |                 6870 |
| xargs.1                          |      1297 |       1295 |        1099 |         1061 |            1326 |                 1123 |
|**Total compressed size**         |**301'464**| **299'793**| **286'682** |  **280'310** |     **307'705** |          **291'395** |
|**Compression time (approx. sec)**|    **241**|     **674**|     **961** |     **1352** |        **3354** |              **n/a** |

At the time of writing, `paq8px v218` likely ranks #1 on the Canterbury corpus.

### Silesia corpus

`paq8px v218` **ranks #1** in [The Silesia Open Source Compression Benchmark](https://mattmahoney.net/dc/silesia.html) at the time of writing.

Results for `paq8px v217` and `v218` together with `cmix v21` as reference:

| File                             | (v217) -12L    | (v218) -12L    | precomp v0.4.7 -cn +<br>cmix v21 (with dict) |
|:---------------------------------|---------------:|---------------:|-----------------------:|
| dickens                          |      1'856'083 |      1'852'861 |              1'802'071 |
| mozilla                          |      6'033'960 |      6'001'978 |              6'634'210 |
| mr                               |      1'748'035 |      1'748'062 |              1'828'423 |
| nci                              |        769'223 |        701'686 |                781'325 |
| ooffice                          |      1'205'106 |      1'205'184 |              1'221'977 |
| osdb                             |      1'955'091 |      1'955'413 |              1'963'597 |
| reymont                          |        697'441 |        675'481 |                704'817 |
| samba                            |      1'577'938 |      1'563'703 |              1'588'875 |
| sao                              |      3'719'241 |      3'719'105 |              3'726'502 |
| webster                          |      4'372'457 |      4'370'696 |              4'271'915 |
| xml                              |        244'861 |        244'571 |                233'696 |
| x-ray                            |      3'502'570 |      3'502'479 |              3'503'686 |
|**Total compressed size**         | **27'682'006** | **27'541'219** |         **28'261'094** |
|**Compression time (approx. sec)**|     **64'402** |     **61'394** |                 **n/a**|

Here `paq8px` produced a smaller total compressed size than `cmix v21`, even though the cmix results include preprocessing with precomp and dictionary data.

### RareWares test samples (16-bit stereo audio)

The [RareWares test samples](http://www.rarewares.org/test_samples/) has no official benchmarking for lossless audio compression.
The files were converted from WavPack to WAV before compression.

Results for `paq8px v215` and `paq8px v217` together with `OptimFrog` as reference:

| File                 |  (v215) -6 |  (v217) -6 | OptimFrog* |
|:---------------------|-----------:|-----------:|-----------:|
| 41_30sec.wav         |  3'283'811 |  3'283'285 |  3'269'665 |
| ATrain.wav           |  1'549'875 |  1'548'979 |  1'510'497 |
| Bachpsichord.wav     |  2'372'713 |  2'371'531 |  2'150'210 |
| Bartok_strings2.wav  |  1'683'560 |  1'682'345 |  1'650'617 |
| BeautySlept.wav      |  1'348'818 |  1'347'487 |  1'342'402 |
| BigYellow.wav        |  3'108'409 |  3'107'413 |  3'092'722 |
| Blackwater.wav       |  2'003'290 |  2'003'114 |  1'961'874 |
| bodyheat.wav         |  2'401'078 |  2'399'093 |  2'464'752 |
| chanchan.wav         |  1'293'093 |  1'292'644 |  1'299'421 |
| DaFunk.wav           |  2'259'112 |  2'257'250 |  2'276'973 |
| death2.wav           |  1'075'118 |  1'073'845 |  1'129'132 |
| Debussy.wav          |  1'304'118 |  1'304'530 |  1'300'765 |
| EnolaGay.wav         |  2'967'231 |  2'966'356 |  2'915'459 |
| experiencia.wav      |  2'419'769 |  2'419'043 |  2'407'521 |
| female_speech.wav    |    941'697 |    941'026 |    951'494 |
| FloorEssence.wav     |  2'093'559 |  2'092'317 |  2'075'225 |
| getiton.wav          |  2'613'600 |  2'613'181 |  2'603'002 |
| gone.wav             |  3'316'859 |  3'316'552 |  3'288'315 |
| Hongroise.wav        |  1'740'649 |  1'741'056 |  1'718'751 |
| Illinois.wav         |  2'776'349 |  2'775'678 |  2'740'986 |
| ItCouldBeSweet.wav   |  1'837'187 |  1'836'645 |  1'833'977 |
| kraftwerk.wav        |  1'800'019 |  1'797'719 |  1'875'449 |
| Layla.wav            |  2'127'201 |  2'126'368 |  2'092'815 |
| Leahy.wav            |  3'658'074 |  3'657'729 |  3'642'629 |
| LifeShatters.wav     |  2'384'127 |  2'384'034 |  2'372'681 |
| macabre.wav          |  1'779'770 |  1'779'400 |  1'738'196 |
| Mahler.wav           |  2'452'483 |  2'452'139 |  2'418'657 |
| male_speech.wav      |    848'470 |    847'438 |    842'498 |
| Mama.wav             |  3'265'384 |  3'261'391 |  3'339'379 |
| MidnightVoyage.wav   |  2'304'076 |  2'303'759 |  2'282'623 |
| mybloodrusts.wav     |  2'367'582 |  2'366'894 |  2'363'087 |
| NewYorkCity.wav      |  3'996'749 |  3'995'804 |  3'990'058 |
| OrdinaryWorld.wav    |  3'116'192 |  3'114'850 |  3'120'641 |
| Polonaise.wav        |  1'522'442 |  1'523'015 |  1'471'865 |
| Quizas.wav           |  2'825'411 |  2'824'099 |  2'825'230 |
| riteofspring.wav     |  1'684'226 |  1'683'747 |  1'779'253 |
| rosemary.wav         |  2'732'578 |  2'731'568 |  2'723'780 |
| Scars.wav            |  2'199'884 |  2'199'366 |  2'190'466 |
| SinceAlways.wav      |  2'097'599 |  2'097'119 |  2'087'695 |
| thear1.wav           |  2'442'228 |  2'442'227 |  2'428'164 |
| TheSource.wav        |  2'325'891 |  2'324'928 |  2'317'006 |
| TomsDiner.wav        |  1'544'343 |  1'543'228 |  1'556'186 |
| trust.wav            |  2'884'743 |  2'882'009 |  2'920'069 |
| Twelve.wav           |  3'619'004 |  3'618'481 |  3'590'123 |
| velvet.wav           |  1'315'243 |  1'313'954 |  1'308'290 |
| Waiting.wav          |  2'185'463 |  2'184'747 |  2'171'128 |
|**Total compressed size**         | **103'869'077** | **103'829'383** | **103'431'728** |
|**Compression time (approx. sec)**|   **5464**   | **5389**     |   **n.a.**   |

*OptimFrog: ofr --encode --preset max %1

The benchmark has not been re-run for `paq8px v218`.
These test samples are not used for broader benchmarking. The rank of `paq8px` is not known.

### Kodak Lossless True Color Image Suite

The [Kodak Lossless True Color Image Suite](https://r0k.us/graphics/kodak/) has no official benchmarking for lossless image compression.
The images were converted from PNG to PPM before compression.

Results for `paq8px v216` and `paq8px v217`:

| File        | (v216) -8 | (v216) -8L | (v217) -8 | (v217) -8L |
|:------------|----------:|-----------:|----------:|-----------:|
| kodim01.ppm |   311'041 |    308'368 |   310'797 |    308'106 |
| kodim02.ppm |   253'450 |    251'836 |   253'329 |    251'754 |
| kodim03.ppm |   197'721 |    196'937 |   197'485 |    196'701 |
| kodim04.ppm |   261'957 |    260'000 |   261'711 |    259'759 |
| kodim05.ppm |   331'739 |    329'007 |   330'644 |    327'964 |
| kodim06.ppm |   285'557 |    283'514 |   285'292 |    283'198 |
| kodim07.ppm |   217'911 |    216'600 |   217'688 |    216'357 |
| kodim08.ppm |   345'388 |    341'889 |   344'517 |    341'102 |
| kodim09.ppm |   241'020 |    239'690 |   240'804 |    239'463 |
| kodim10.ppm |   248'231 |    246'909 |   248'005 |    246'634 |
| kodim11.ppm |   274'410 |    272'358 |   274'262 |    272'225 |
| kodim12.ppm |   228'194 |    226'771 |   228'116 |    226'659 |
| kodim13.ppm |   391'199 |    386'219 |   390'452 |    385'444 |
| kodim14.ppm |   308'099 |    305'980 |   307'717 |    305'535 |
| kodim15.ppm |   248'917 |    247'415 |   248'539 |    247'084 |
| kodim16.ppm |   234'509 |    233'018 |   234'385 |    232'877 |
| kodim17.ppm |   248'004 |    246'795 |   247'871 |    246'623 |
| kodim18.ppm |   354'058 |    349'594 |   353'374 |    348'910 |
| kodim19.ppm |   287'245 |    285'196 |   286'950 |    284'885 |
| kodim20.ppm |   235'456 |    234'142 |   235'085 |    233'780 |
| kodim21.ppm |   292'118 |    290'043 |   291'740 |    289'629 |
| kodim22.ppm |   322'014 |    318'229 |   321'487 |    317'730 |
| kodim23.ppm |   244'400 |    243'012 |   244'129 |    242'730 |
| kodim24.ppm |   292'609 |    289'249 |   291'873 |    288'564 |
|**Total compressed size**         | **6'665'247** | **6'602'771** | **6'646'252** | **6'593'713** |
|**Compression time (approx. sec)**|   **1'978**   | **5'941**     |   **2'030**   | **5'942**     |

The benchmark has not been re-run for `paq8px v218`.
Based on the available results, `paq8px v217` appears to rank #1 among the compared lossless compressors that do not use pre-trained models.

Other compressors for reference:
[GitHub - WangXuan95/Image-Compression-Benchmark: A comparison of many lossless image compression formats.](https://github.com/WangXuan95/Image-Compression-Benchmark?tab=readme-ov-file#kodak-rgb-24-images-28-mb)


### ImgInfo RGB testset

The [ImgInfo RGB test set](https://imagecompression.info/test_images/) has no official benchmarking for lossless image compression.

Results for `paq8px v215` and `paq8px v216`:

| File                             |      (v215) -8L |      (v216) -8L |
|:---------------------------------|----------------:|----------------:|
| artificial.ppm                   |         394'150 |       389'754   |
| big_building.ppm                 |      42'805'256 |    42'787'125   |
| big_tree.ppm                     |      36'668'068 |    36'655'792   |
| bridge.ppm                       |      16'805'572 |    16'804'029   |
| cathedral.ppm                    |       6'468'273 |     6'465'335   |
| deer.ppm                         |      18'110'156 |    18'111'914   |
| fireworks.ppm                    |       3'129'441 |     3'128'678   |
| flower_foveon.ppm                |       1'613'759 |     1'612'822   |
| hdr.ppm                          |       4'602'334 |     4'598'424   |
| leaves_iso_1600.ppm              |       8'034'152 |     8'030'175   |
| leaves_iso_200.ppm               |       6'212'126 |     6'207'390   |
| nightshot_iso_100.ppm            |       4'477'648 |     4'472'285   |
| nightshot_iso_1600.ppm           |       9'139'073 |     9'135'006   |
| spider_web.ppm                   |       5'413'843 |     5'412'180   |
|**Total compressed size**         | **163'873'851** | **163'810'909** | 
|**Compression time (approx. sec)**|     **111'420** |     **128'371** |

The benchmark has not been re-run for `paq8px v217` or `v218`.
At the time of writing, `paq8px v217` likely ranks #1 on the ImgInfo RGB test set among lossless compressors with no pre-trained models.

Other compressors for reference:
[GitHub - WangXuan95/Image-Compression-Benchmark: A comparison of many lossless image compression formats.](https://github.com/WangXuan95/Image-Compression-Benchmark?tab=readme-ov-file#imginforgb-rgb-14-images-470-mb)

### Lossless Photo Compression Benchmark (LPCB)

`paq8px v206` **ranked #1** at [Lossless Photo Compression Benchmark](http://qlic.altervista.org/).

The benchmark has not been rerun for later versions.

### Large Text Compression Benchmark (LTCB)

`paq8px v206` **ranked #20** at [Large Text Compression Benchmark](https://www.mattmahoney.net/dc/text.html) at the time of writing.  
Note, that unlike paq8px, most higher-ranked compressors are either specifically tuned for enwik8/enwik9 or Hutter Prize submissions (not general purpose compressors).  
They often apply preprocessing specific to enwik9 (e.g., word replacement, article reordering) and may include substantial pre-computed external data.  

The benchmark has not been rerun for later versions.

### Darek's corpus (DBA)

Darek's benchmark is not an exhaustive benchmark – it targets only high-end compressors.

See the last results in [Darek's post to the encode.su forum](https://encode.su/threads/342-paq8px?p=88318&viewfull=1#post88318) from 2026 including results for v216.

`paq8px v216` **ranked #1** at that time.

### MaximumCompression benchmark

The MaximumCompression benchmark is no longer actively maintained and has no up-to-date official listing.  
The official site was last updated in 2011. At that time `paq8px` **ranked #1**.

See `paq8px` evolution on the MaximumCompression benchmark up until `paq8px v216` in [Darek's post to the encode.su forum](https://encode.su/threads/342-paq8px?p=88359&viewfull=1#post88359) from 2026.

Compressed sizes for v217 and v218 with compression option `-12L`.

| File                     |  (v217) -12L  |  (v218) -12L  |
|:-------------------------|--------------:|--------------:|
|A10.jpg                   |       614'387 |       614'387 |
|acrord32.exe              |       775'742 |       775'725 |
|english_mc.dic            |       331'399 |       330'879 |
|FlashMX.pdf               |     1'238'817 |     1'238'412 |
|fp.log                    |       197'710 |       172'993 |
|mso97.dll                 |     1'112'179 |     1'112'187 |
|ohs.doc                   |       437'711 |       437'673 |
|rafale.bmp                |       438'555 |       438'555 |
|vcfiu.hlp                 |       238'601 |       238'620 |
|world95.txt               |       307'926 |       307'609 |
|**Total compressed size** | **5'693'027** | **5'667'040** |
|**Compression time (sec)**|    **17'423** |    **17'327** |

Based on the available results, `paq8px v218` appears to remain #1 on this benchmark.

### SuperCompression.org Archivers Chart

The [SuperCompression.org Archivers Chart](https://supercompression.org/wp-content/uploads/chart/chart.htm) lists `paq8px v208fix1` as #1.  
`paq8px` was tested without the LSTM model and at a low memory setting (-3).  
The benchmark has not been updated for newer `paq8px` versions.

### fenwik9 benchmark

`paq8px v210` **ranked #1** in the [fenwik9 benchmark](https://encode.su/threads/3873-fenwik9-benchmark-results).  
This is a non-standard but exhaustive single-file benchmark maintained by Sportman.
The benchmark has not been updated for newer `paq8px` versions.

### World English Bible benchmark (WEB)

`paq8px v208fix1` **ranked #1** in the [World English Bible benchmark](https://encode.su/threads/4314-World-English-Bible-benchmark-results).  
This is a non-standard but exhaustive single-file benchmark maintained by Sportman.  
The benchmark has not been updated for newer `paq8px` versions.


### Benchmarking Notes

> [!WARNING]
> When a compressor uses a substantial amount of external data, such as...
>   - **pre-trained models** (e.g. paq8px: pre-trained weight repositories `-R`)
>   - **word lists** for model pre-training (e.g. paq8px: text pre-training `-T`)
>   - **dictionaries** for word replacement transformation or sorted dictionaries containing pre-computed semantic information (e.g. cmix: dictionary preprocessing)
>   - pre-calculated **content sorting** (e.g. cmix: new_article_order for sorting articles in enwik9)
>   
> ...the comparison is **unfair** when this information is not accounted for, i.e. their size and/or runtime is not included as part of the compressed size/time.
> Unless explicitly stated otherwise, we benchmark `paq8px` in a fully self-contained configuration, learning data from scratch without such external resources.
> We apply the same criterion when evaluating all compressors compared with `paq8px`.

> [!NOTE]
> 1) Some compressors use text-preprocessing with external dictionaries (e.g. `cmix v21`). While `paq8px` doesn't use such techniques, external preprocessing tools (such as [fxd](https://github.com/kaitz/fxd) or `cmix -s`) may optionally be applied to text files to improve compression performance.
> 2) Benchmarks and leaderboards change over time – rankings may shift.
> 3) Hardware does not affect compression ratio and memory use, but it does affect runtime; reported times are approximate on an AVX2-capable system and provided for context only.

<a id="timeline"></a>
## PAQ8PX contribution timeline

`paq8px` is a branch of the PAQ compressor series, descended from earlier versions such as PAQ7 and the PAQ8 variants (e.g., PAQ8A-PAQ8P).

Development began in 2009 and remains active, supported by a global community of contributors. 

Work has focused on expanding model coverage (images, audio, executables, text) with emphasis on compression ratio.

The table below highlights milestones, contributors, and notable changes over the years.

| Year         | Versions   | Contributors & Highlights |
|--------------|------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Pre-2009** | PAQ roots  | **Matt Mahoney**: Original PAQ author. Early branches (`paq8hp*`, `paq8fthis*`, `paq8p3`, `lpaq1`) introduced context maps with 16-bit checksums, probabilistic state tables, specialized models (JPEG, sparse, DMC, distance-based), exe model/filter. Added directory compression and drag-and-drop (PAQ8A), BMP/PGM/JPEG/WAV support, APM/StateMap optimizations. |
| **2009**     | v0–v67     | **Jan Ondrus**: Founded `paq8px`, adding TGA/TIFF/AIFF/MOD/S3M models, PPM/PBM compression, CD sector transform, exe filters, recursive sub-blocks, WAV-model improvements. <br> **Simon Berger**: TGA 24/8-bit, TIFF/AIFF improvements, MSVC fixes, compression pipeline rewrite. <br> **LovePimple**: Portability fixes. |
| **2010**     | v68–v69    | **Jan Ondrus**: Added `-l` listing option, fix for multi-path file compression.  |
| **2016**     | v70–v75    | **Jan Ondrus**: Add zlib recompression (initially unstable), PDF image support, Base64 transform, GIF recompression, and paq8pxd model updates (incl. im8bitModel), plus multiple bugfixes (zlib header/progress display, Base64, GIF). |
| **2017**     | v76–v127   | **Márcio Pais**: JPEG upgrades (subsampling, thumbnails, MJPEG), record/BMP models, grayscale detection, XML model, x86/x64 pre-training, PNG recompression, DEFLATE MTF + brute force, dBASE parsing, adaptive learning rate, English stemmer. <br> **Jan Ondrus**: JPEG tweaks, PAM format detection, block handling, PDF 4-bit fix. <br> **Zoltán Gotthardt**: Fixes, MSVC/Array/`ilog2` fixes, faster JPEG learning rate, IO improvements. <br> **Mauro Vezzosi**: Bug reports, dmcModel patch. |
| **2018**     | v128–v173  | **Márcio Pais**: Extended text modeling (English/French/German stemmers, language detection, SparseMatchModel, SSE refinements, RLE/EOL transforms), 8bpp/24–32bpp image model improvements, JPEG tweaks, pre-training refinements. <br> **Zoltán Gotthardt**: New CLI and file handling, DMC enhancements, hashing improvements, charGroupModel, compiler/portability fixes. <br> **Andrew Epstein**: AVX2 optimizations, macOS build fixes. |
| **2019**     | v174–v183  | **Márcio Pais**: Added linearPredictionModel, audio8bModel, audio16bModel, new image/GIF/TIFF handling, text model with word embeddings. <br> **Zoltán Gotthardt**: refactoring (global scope cleanup, model factory, Shared struct), improved WordModel (PDF text extraction, pre-training), enhancements to StateMap, ContextMap2, MatchModel, and NormalModel. |
| **2020**     | v184–v200  | **Andrew Epstein**: Code cleanup, modularization, Doxygen docs. <br> **Moisés Cardona**: ARM/NEON support, base64 fix, SIMD work. <br> **Zoltán Gotthardt**: Refactoring (predictor separation, RNG, ContextMap), Sparse/SparseBit/Indirect model improvements, fixes, cleanup. <br> **Márcio Pais**: LSTM model (pre-training, retraining, x86/64 optimizations), DEC Alpha transform/model, new SSE stages. <br> **Surya Kandau**: JPEG model refinements. |
| **2021**     | v201–v206  | **Zoltán Gotthardt**: Improved IndirectContext/MatchModel, added high-precision arithmetic encoder & APMPost, introduced ChartModel, MRB detection, metadata modeling, separate mixers per block type, refined text detection, and `-skipdetection` option. |
| **2022**     | v207       | **Zoltán Gotthardt**: PNG filtering moved to transform layer; DEC-Alpha detection via object signature; TAR detection/transform; base85 filter (from paq8pxd); structured-text WordModel (linemodel) enhancements; separate LSTM per main context. |
| **2023**     | v208       | **Zoltán Gotthardt**: TAR detection fixes; new -forcetext option; enhanced 1-bit image model; shifted contexts (fewer in IndirectModel, added to WordModel for TEXT); refactors; Pavel Rosický: AVX512 detection. |
| **2025**     | v209       | **Zoltán Gotthardt**: Model tweaks (initialized mixer weights; corrected matchmodel context); TEXT detection fixes; build/toolchain updates. |
| **2026**     | v210–v218  | **Zoltán Gotthardt**: LSTM model enhancements, speed improvements, tuned Audio16BitModel, enhanced 1/8/24/32-bit and JPEG image models, enhanced LinearPredictionModel, NestModel; introduced SimilarityModel, TableModel, introduced 3-layer mixer, fixed TIFF detection, Enhanced PDF parsing. |

This timeline is not exhaustive; see [CHANGELOG](CHANGELOG) for details.

## Notable borrows

`paq8px` incorporates ideas and code from a range of sources, often adapted and extended to fit the project’s design:

- **UTF-8 detection** – based on Bjoern Hoehrmann's [UTF decoder DFA](http://bjoern.hoehrmann.de/utf-8/decoder/dfa/); integrated by Zoltán Gotthardt
- **Base64 transform** – from paq8pxd by Kaido Orav; integrated by Jan Ondrus
- **Base85 transform** – from paq8pxd by Kaido Orav; integrated by Zoltán Gotthardt
- **MRB detection** – from paq8pxd by Kaido Orav; integrated with enhancements by Zoltán Gotthardt
- **zlib recompression** – from AntiZ; integrated by Jan Ondrus
- **Text modeling with stemming** – based on the Porter/Porter2 stemmers; integrated by Márcio Pais
- **Audio modeling ideas** – based on 'An asymptotically Optimal Predictor for Stereo Lossless Audio Compression' by Florin Ghido; integrated with enhancements by Márcio Pais
- **Image modeling ideas** – from Emma by Márcio Pais
- **EXE model** – incorporates ideas from [DisFilter](http://www.farbrausch.de/~fg/code/disfilter/) by Fabian Giesen; integrated with enhancements by Márcio Pais
- **ChartModel** – from paq8kx7; integrated with enhancements by Zoltán Gotthardt
- **MatchModel** – ideas from Emma; integrated by Márcio Pais
- **MatchModel** – improvements from paq8gen; integrated by Zoltán Gotthardt
- **LSTM model** – adapted from cmix by Byron Knoll; integrated with enhancements by Márcio Pais, further enhancements based on ligru-compress by Zoltán Gotthardt
- **OLS predictor** – by Sebastian Lehmann; integrated by Márcio Pais
- **LMS predictor** – by Sebastian Lehmann; integrated by Márcio Pais

## Similar compressors

- [paq8pxd](https://github.com/kaitz/paq8pxd) by Kaido Orav
- [cmix](https://www.byronknoll.com/cmix.html) by Byron Knoll

## Works referencing PAQ8PX

- **2026** *Data Compression in LoRa Networks: Performance and Energy Trade-Offs of Classical and Cutting-Edge Compression Algorithms*  
Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC12987361/  

- **2026** *Micro-Diffusion Compression: Binary Tree Tweedie Denoising for Online Probability Estimation*  
Link: https://arxiv.org/html/2603.08771v3  
Link: https://arxiv.org/pdf/2603.08771v3

- **2026** *StateSMix: Online Lossless Compression via Mamba State Space Models and Sparse N-gram Context Mixing*  
Link: https://arxiv.org/html/2605.02904v1  
Link: https://arxiv.org/pdf/2605.02904v1

- **2026** *Nacrith: Neural Lossless Compression via Ensemble Context Modeling and High-Precision CDF Coding*  
Link: https://arxiv.org/html/2602.19626v1  
Link: https://arxiv.org/pdf/2602.19626  

- **2026** *Frequency-Ordered Tokenization for Better Text Compression*  
Link: https://arxiv.org/html/2602.22958  
Link: https://arxiv.org/pdf/2602.22958

- **2025** *A study of the cutting-edge general-purpose compressors’ performance on the normalized genome sequence*  
Link: https://www.sciencedirect.com/science/article/abs/pii/S2452014425002316  

- **2024** *Mutual information as a measure of mixing efficiency in viscous fluids*  
Link: https://inis.iaea.org/records/psfex-kh184/files/10.1103_PhysRevResearch.6.L022050.pdf  
Link: https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.6.L022050  

- **2023** *Benchmarking Lossless Still Image Codecs: Perspectives on Selected Compression Standards From 1992 Through 2022*  
Link: https://www.researchgate.net/publication/373567286_Benchmarking_Lossless_Still_Image_Codecs_Perspectives_on_Selected_Compression_Standards_From_1992_through_2022  

- **2020** *Multi-modal medical image registration using normalized compression distance*  
Link: https://www.iadisportal.org/ijcsis/papers/2012140104.pdf  

- **2019** *Improving Lossless Image Compression with Contextual Memory*  
Link: https://www.mdpi.com/2076-3417/9/13/2681  
Link: https://www.researchgate.net/publication/334136036_Improving_Lossless_Image_Compression_with_Contextual_Memory  

- **2012** *Using Normalized Compression Distance for image similarity measurement: an experimental study*  
Link: https://link.springer.com/article/10.1007/s00371-011-0651-2  
(not open access)  

- **2010** *A Unique Perspective on Data Coding and Decoding*  
Link: https://www.mdpi.com/1099-4300/13/1/53  
Link: https://www.researchgate.net/publication/49596054_A_Unique_Perspective_on_Data_Coding_and_Decoding  


## Copyright

Copyright (C) 2009-2026 Matt Mahoney, Serge Osnach, Alexander Ratushnyak, Bill Pettis, Przemyslaw Skibinski, Matthew Fite, wowtiger, Andrew Paterson, 
Jan Ondrus, Andreas Morphis, Pavel L. Holoborodko, Kaido Orav, Simon Berger, Neill Corlett, Márcio Pais, Andrew Epstein, Mauro Vezzosi, Zoltán Gotthardt, Moisés Cardona and others.

We would like to express our gratitude for the endless support of many contributors who encouraged `paq8px` development with ideas, testing, compiling, debugging: 
LovePimple, Skymmer, Darek, Stephan Busch, m^2, Christian Schneider, pat357, Rugxulo, Gonzalo, a902cd23, pinguin2, Luca Biondi,
and the broader community at [encode.su](https://encode.su/threads/342-paq8px).

## License

> This program is free software; you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation; either version 2 of the License, or (at your option) any later version.
> This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  

See the [GNU General Public License](http://www.gnu.org/copyleft/gpl.html) for more details.

A summary in plain language is available at [https://tldrlegal.com/license/gnu-general-public-license-v2](https://tldrlegal.com/license/gnu-general-public-license-v2).
