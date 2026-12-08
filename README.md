# SSH-Ed25519-VanityGen
SSH Vanity ed25519 key generator.

<img src="https://img.icons8.com/emoji/24/000000/russia-emoji.png"/> [описание на русском](https://github.com/Aminuxer/SSH-Ed25519-VanityGen/blob/master/README.ru.md)

Scripts to generate vanity OpenSSH Ed25519 keys with your desired string *INSIDE* the public key body.
Your authorized_keys files become more readable; comments can correlate with strings INSIDE the key body.

Note: a vanity string is not a defence against look-alike keys. Anyone can generate a key with the same
4–6 characters in seconds or minutes (see the tables below), so always compare the whole key or its
fingerprint (`ssh-keygen -lf <file>`).

## Versions
1. `ssh_ed25519_vanity_multicpu.py` — CPU version.
   Python 3 multiprocessing version. Loads CPU cores only.

2. `OpenCL-GPU/ssh_ed25519_vanity_gpu_opencl.py` — GPU (OpenCL) version.
   Python 3 multiprocessing + OpenCL (pyopencl) version. Loads OpenCL devices only (GPU, FPGA?).

## Installation and requirements

### 0. Dependencies

- CPU version: **Python 3.6+**, **cryptography 2.5+**
- GPU version: **Python 3.12+**, **cryptography 3.1+**, **pyopencl 2026.1+**

Install the `cryptography` package with the OS package manager or with pip:

```bash
sudo dnf install python3-cryptography    # Fedora / RHEL
```
```bash
sudo apt install python3-cryptography    # Debian / Ubuntu
```
```bash
pip3 install "cryptography>=2.5"         # any OS
```

### 1. For the GPU (OpenCL) version, also install pyopencl

```bash
sudo dnf install python3-pyopencl        # Fedora / RHEL
```
```bash
sudo apt install python3-pyopencl        # Debian / Ubuntu
```
```bash
pip3 install "pyopencl>=2026.1"          # any OS
```

If your distribution ships versions that are too old, try `OpenCL-GPU/_pip-install-deps.sh`.

Running the generator under a separate user account is good practice.

#### Check versions
```bash
# CPU-only version
python3 -c "import sys; print('Python:', sys.version)"
python3 -c "import cryptography; print('cryptography:', cryptography.__version__)"

# Also check for GPU version
python3 -c "import pyopencl; print('pyopencl:', pyopencl.__version__)"
```

## Usage

On CPU only:
```bash
python3 ssh_ed25519_vanity_multicpu.py User
```

On GPU:
```bash
python3 OpenCL-GPU/ssh_ed25519_vanity_gpu_opencl.py User
```

Example output

```
[*] Accepted patterns: User
[*] Case insensitive: False
[*] Debug mode: False
[*] Using 8 worker processes

[+] Found match for 'User'!                                                          \    /
[+] Public key: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOgoT3M3vgzd9RuPqE4cS5v8xdjtHbY8CKUserCvVGxc User
[!] Output to console (file save skipped or failed):                                 /    \
-----BEGIN OPENSSH PRIVATE KEY-----
...
-----END OPENSSH PRIVATE KEY-----

[*] Continuing search for remaining patterns...

[+] Checked keys: 3208 (avg ~1152 keys/sec)
[+] Total time: 15s
[+] Checked keys: 3208
```

## Options

| Option | Description |
|---|---|
| `-i` | Case-insensitive matching. |
| `-w N` | Number of workers (processes). Default: number of CPU cores (CPU version) or of GPUs (GPU version). |
| `-o PREFIX` | Output file name prefix for the found key(s). |
| `--debug` | Print the hex seed (private key bytes!) for debugging. |
| `--patterns-file FILE` | Text file with patterns, one per line. |

GPU-specific options:

| Option | Description |
|---|---|
| `--opencl-devices a,b,c` | Use these device IDs only (`-w` is ignored). |
| `--load-percent 1-100` | Percentage of GPU cores to use (default: 100). |

Options must be specified after the pattern or the patterns file.

Example command:

```bash
python3 ssh_ed25519_vanity_multicpu.py User -w 6 -i -o user_key
```
Example Output:
```
[*] Accepted patterns: User
[*] Case insensitive: True
[*] Debug mode: False
[*] Using 8 worker processes

[+] Found match for 'User'!                                                           \    /
[+] Public key: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINjlM36Apehfaws+7SePQQXLha1142WsZlsuSerI7+r+
[+] Written: user_key-User-202607....pub and user-key-User-202607...                  /    \
[*] Continuing search for remaining patterns...

[+] Checked keys: 1254 (avg ~1589 keys/sec)
[+] Total time: 20s
[+] Checked keys: 1254
```

The private key is written without a passphrase. To add one:

```bash
ssh-keygen -p -f <private-key-file>
```

Multi-patterns example:
```
cat patterns-list.txt
Use+
USE+
Use-
-US-
/US+
```

Example output:
```
python3 ssh_ed25519_vanity_multicpu.py --patterns-file patterns-list.txt -o KEYS
[-] Warning: Skipping invalid pattern: 'Use-'
[-] Warning: Skipping invalid pattern: '-US-'
[*] Accepted patterns: Use+, USE+, /US+
[*] Case insensitive: False
[*] Debug mode: False
[*] Using 8 worker processes

[+] Found match for 'Use+'!                                                  \    /
[+] Public key: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIDy5zVZ/dic/CYpAA+JRFJvC+NUse+Z/Z3yXJdwMkGiS Use+
[+] Written: KEYS-Use_-2026....pub and KEYS-Use_-2026... (mode 600)
[*] Continuing search for remaining patterns...

[+] Found match for '/US+'!                                 \   /
[+] Public key: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFrJnfh1/US+XNiYaNJXMFv9ytKxUuJmSeYx7nv1yuMx /US+
[+] Written: KEYS-_US_-2026....pub and KEYS-_US_-2026... (mode 600)
[*] Continuing search for remaining patterns...

[+] Found match for 'USE+'!                                                              \    /
[+] Public key: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIBkZmpR+3nmBzrATC1lYcPSJUnb/OZBfOkNIWCUSE+nz USE+
[+] Written: KEYS-USE_-2026....pub and KEYS-USE_-2026... (mode 600)
[*] Continuing search for remaining patterns...

[+] Checked keys: 35,004 (avg ~6,903 keys/sec)
[+] Total time: 5s
[+] Checked keys: 35,004
```


##  FAQ
* Can I specify more workers than vCPUs?
  - Yes. You can try different values.

* Will regular expressions be supported in patterns?
  - No. Too slow.

* I have problems preparing the environment.
  - Install the pip dependencies into your user profile with `OpenCL-GPU/_pip-install-deps.sh`.
  - Make a venv with `OpenCL-GPU/_pip-install-deps_manual_venv.sh`.
  - Use podman/docker with `OpenCL-GPU/docker-env/run-podman-gpu.sh` / `docker-env/run-podman-cpu.sh`.

* How do I run the containers? What is the difference?
  - `OpenCL-GPU/docker-env/run-podman-gpu.sh` — GPU version. Detects the container tool (podman/docker), the GPU vendor and the OS family (different glibc / OpenCL drivers) and runs the search on the GPU in a container. Images and containers are named `25519*gpu` (`podman images -a` / `podman ps -a`).
  - `docker-env/run-podman-cpu.sh` — CPU version. Builds the image from `Dockerfile.cpu` (based on `python:3.14-slim`) and runs the search on the CPU in a container. Names: `25519*cpu`.
  - `docker-env/run-podman-cpu-alpine.sh` — CPU version. Builds the image from `Dockerfile.cpu-alpine` (Alpine Linux, musl) and runs the search on the CPU in a container. Names: `25519*cpu-alpine`.

  The shell scripts are the easiest way to run these containers: they mount the OpenCL files and drivers correctly and map paths and file options.

* How fast are keys checked?

##### CPU:

| Hardware | Cores used (-w) | Cores ALL | ~ keys per second |
|---|---|---|---|
| Celeron 633 [env-ed25519-translation] | 1 | 1 | 33 |
| Celeron 633 [native x86 python 3.8.10] | 1 | 1 | 261 |
| Celeron 433 [native x86 python 3.8.10] | 1 | 1 | 275 |
| AMD Turion II Neo N40 | 2 | 2 | 8 000 |
| Raspberry Pi 4 Model B Rev 1.5 [ARM]  | 4 | 4 | 10 000 |
| Core i5 650 3.20 GHz  | 4 | 4 | 22 000 |
| Celeron G9300 2.80 GHz | 2 | 2 | 30 000 |
| Xeon X3450 2.67GHz | 8 | 8 | 37 000 |
| AMD Opteron(tm) Processor 2386 SE | 8 | 8 | 44 000 |
| Core-i7 2700K 3.40 GHz | 8 | 8 | 45 000 |
| Core i7-6700HQ 2.60 GHz  | 8 | 8 |  63 000  |
| Core i7-7700K 4.50 GHz  | 8 | 8 |  67 000  |
| Apple Silicon M4 CPU [ARM]  | 10 | 10 |  75 000  |
| Xeon CPU E5-2670 2.60 GHz  | 20 | 32 | 140 000 |
| 2x Xeon CPU E5-2667 v4 3.60 GHz  | 32 | 32 | 232 000 |
| 2x AMD EPYC 7502 3.35 GHz | 128 | 128 | 315 000 |
| 2x AMD EPYC 9334 3.90 GHz | 128 | 128 | 640 000 |

##### GPU:

| Hardware | CU * WG | Cores ALL | ~ keys per second |
|---|---|---|---|
| GTX 1070 | 15 * 1024 | 15360 | 2 300 000 |
| GTX 1080 Ti | 28 * 1024 | 28672 | 3 200 000 |
| RTX 3060 | 28 * 1024 | 28672 | ??? |
| RTX 5070 | 48 * 1024 | 49152 | ??? |
| H100 NVL | 132 * 1024 | 135168 | 27 800 000 |
| H100 PCIe | 114 * 1024 | 116736 | 24 200 000 |

* How many keys must be checked to find a pattern?
  - Estimate with this formula (N = pattern length; the pattern can start at 44 − N positions
    of the 43 variable base64 characters):
     C = ( ln(1/(1‑P)) * 64^N ) / ( 44‑N )

     $$ C = \frac{64^{N} \ln \bigl(\frac{1}{1-P}\bigr)}{44 - N} $$

     Estimated number of keys for a target probability P (%):

| N \ P | 50 | 90 | 99 | 99,9 |
|---|---|---|---|---|
| 2 | 68 | 225 | 449 | 674 |
| 3 | 4432 | 14722 | 29444 | 44167 |
| 4 | 290727 | 965774 | 1931548 | 2897323 |
| 5 | 19083618 | 63394408 | 126788816 | 190183224 |
| 6 | 1253492409 | 4164011651 | 8328023302 | 12492034952 |
| 7 | 82391717274 | 273699360399 | 547398720798 | 821098081197 |
| 8 | 5419544069588 | 18003335706245 | 36006671412489 | 54010007118734 |
| 9 | 356760843895163 | 1185133870491068 | 2370267740982136 | 3555401611473203 |
| 10 | 23504243833093117 | 78079407938235053 | 156158815876470107 | 234238223814705160 |

or with normalization:

$$ C(N, p) = 2^{256} \left[ 1 - \exp\left( -\frac{64^N \ln \left(\frac{1}{1-p}\right)}{(44 - N) \cdot 2^{256}} \right) \right] $$

* My hardware is too old (i686) and so is my Python (3.6).
  - Run the CPU version with the `--debug` option;
  - Use the printed seed (this data is secret!) to generate the key pair with `seed-2-openssh-key.py` on newer hardware.

* Is it really 100% vibe coding?
  - Yes. QWEN-Coder-Next 80B/3B

* What about cryptographic reliability?
  - It relies on Ed25519 and the quality of Python's `os.urandom()`.

