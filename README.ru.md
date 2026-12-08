# SSH-Ed25519-VanityGen
Генератор "красивых" (SSH-Vanity) ed25519-ключей.

<img src="https://img.icons8.com/emoji/24/000000/united-kingdom-emoji.png"/> [English readme](https://github.com/Aminuxer/SSH-Ed25519-VanityGen/blob/master/README.md)

Скрипты для генерации ключей Ed25519 с вашей строкой внутри тела ключа.
Ваши файлы authorized_keys станут чуть более читаемы; комментарий к ключу может коррелировать с телом ключа.

Важно: строка внутри ключа не защищает от «фейковых» ключей, похожих на ваш. Ключ с теми же 4–6 символами
любой подберёт за секунды или минуты (см. таблицы ниже), поэтому всегда сверяйте ключ целиком или его
отпечаток (`ssh-keygen -lf <файл>`).

## Версии
1. `ssh_ed25519_vanity_multicpu.py` — версия только для CPU.
   Многопроцессная версия на Python 3. Нагружает только процессорные ядра.

2. `OpenCL-GPU/ssh_ed25519_vanity_gpu_opencl.py` — GPU-версия (OpenCL).
   Многопроцессная версия на Python 3. Нагружает только ядра OpenCL (видеокарты, вычислители FPGA?).

## Установка и системные требования.

### 0. Зависимости

- CPU-версия: минимум **Python 3.6+**, **cryptography 2.5+**
- GPU-версия: минимум **Python 3.12+**, **cryptography 3.1+**, **pyopencl 2026.1+**

Установите пакет `cryptography` пакетным менеджером ОС или через pip:

```bash
sudo dnf install python3-cryptography    # Fedora / RHEL
```
```bash
sudo apt install python3-cryptography    # Debian / Ubuntu
```
```bash
pip3 install "cryptography>=2.5"         # любая ОС
```

### 1. Для GPU-версии (OpenCL: видеокарты, FPGA) также установите pyopencl

```bash
sudo dnf install python3-pyopencl        # Fedora / RHEL
```
```bash
sudo apt install python3-pyopencl        # Debian / Ubuntu
```
```bash
pip3 install "pyopencl>=2026.1"          # любая ОС
```

Если версии пакетов в вашей системе слишком старые, попробуйте сперва скрипт `OpenCL-GPU/_pip-install-deps.sh`.

Хорошей практикой считается запуск генератора от имени отдельного пользователя в системе.

#### Проверка версий
```bash
# только CPU версия
python3 -c "import sys; print('Python:', sys.version)"
python3 -c "import cryptography; print('cryptography:', cryptography.__version__)"

# GPU-версия
python3 -c "import pyopencl; print('pyopencl:', pyopencl.__version__)"
```

## Использование

Пример с использованием только CPU:
```bash
python3 ssh_ed25519_vanity_multicpu.py User
```

Пример для видеокарты:
```bash
python3 OpenCL-GPU/ssh_ed25519_vanity_gpu_opencl.py User
```

Пример вывода:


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

## Опции
| Опция | Описание |
|---|---|
| `-i` | Нечувствительность к регистру. Сильно ускоряет поиск ключа, но регистр символов вряд ли совпадёт. |
| `-w N` | Число потоков/вычислителей. По умолчанию — число ядер CPU или число видеокарт. |
| `-o PREFIX` | Выходной файл(ы) для найденных ключей (префикс пути и имени). |
| `--debug` | Печатать HEX-зерно (секретные байты!) для отладки. |
| `--patterns-file FILE` | Файл со списком шаблонов, по одному на строку. |

Специфичные для GPU-версии:

| Опция | Описание |
|---|---|
| `--opencl-devices a,b,c` | Использовать только заданные OpenCL-устройства по их номеру (опция `-w` игнорируется). |
| `--load-percent 1-100` | Какой % микроядер каждого GPU будет использован (по умолчанию: 100). |

Опции должны указываться после шаблона.

Пример команды:
```bash
python3 ssh_ed25519_vanity_multicpu.py User -w 6 -i -o user_key
```
Пример вывода:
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


Приватный ключ сохраняется без пароля. Добавить пароль:

```bash
ssh-keygen -p -f <файл_приватного_ключа>
```

Поиск по нескольким шаблонам сразу:
```
cat patterns-list.txt
Use+
USE+
Use-
-US-
/US+
```

Пример вывода:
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
[+] Written: KEYS-Use_-20260724-223234.pub and KEYS-Use_-2026... (mode 600)
[*] Continuing search for remaining patterns...

[+] Found match for '/US+'!                                 \   /
[+] Public key: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFrJnfh1/US+XNiYaNJXMFv9ytKxUuJmSeYx7nv1yuMx /US+
[+] Written: KEYS-_US_-20260724-223237.pub and KEYS-_US_-2026... (mode 600)
[*] Continuing search for remaining patterns...

[+] Found match for 'USE+'!                                                              \    /
[+] Public key: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIBkZmpR+3nmBzrATC1lYcPSJUnb/OZBfOkNIWCUSE+nz USE+
[+] Written: KEYS-USE_-20260724-223238.pub and KEYS-USE_-2026... (mode 600)
[*] Continuing search for remaining patterns...

[+] Checked keys: 35,004 (avg ~6,903 keys/sec)
[+] Total time: 5s
[+] Checked keys: 35,004
```

##  FAQ
* Можно ли указать больше потоков, чем ядер ?
  - Да. Можно попробовать разные варианты.

* Будет ли добавлена поддержка регулярных выражений для шаблонов ?
  - Точно нет. Они слишком медленные.

* Столкнулся со сложностями подготовки окружения.
  - Попробуйте установить pip-зависимости в профиль пользователя с помощью `OpenCL-GPU/_pip-install-deps.sh`.
  - Попробуйте сделать отдельный venv с помощью `OpenCL-GPU/_pip-install-deps_manual_venv.sh`.
  - Попробуйте использовать podman/docker с помощью скриптов `OpenCL-GPU/docker-env/run-podman-gpu.sh` / `docker-env/run-podman-cpu.sh`.

* Как запускать контейнеры? Чем они отличаются?
  - `OpenCL-GPU/docker-env/run-podman-gpu.sh` — GPU-версия. Определяет контейнерную среду (podman/docker), производителя GPU и семейство ОС (разные glibc / драйверы OpenCL) и запускает вычисления на GPU в контейнере. Образы и контейнеры называются `25519*gpu` (`podman images -a` / `podman ps -a`).
  - `docker-env/run-podman-cpu.sh` — CPU-версия. Собирает образ из `Dockerfile.cpu` (на основе `python:3.14-slim`) и запускает вычисления на CPU в контейнере. Имена: `25519*cpu`.
  - `docker-env/run-podman-cpu-alpine.sh` — CPU-версия. Собирает образ из `Dockerfile.cpu-alpine` (Alpine Linux, библиотека musl) и запускает вычисления на CPU в контейнере. Имена: `25519*cpu-alpine`.

  Эти контейнеры проще всего запускать через sh-скрипты: они правильно монтируют библиотеки и драйверы OpenCL, пути и файловые параметры.

* Как быстро проверяются ключи ?

##### CPU:

| Процессор | Ядер использовано (-w) | Ядер всего | ~ ключей в секунду |
|---|---|---|---|
| Celeron 633 [env-ed25519-translation] | 1 | 1 | 33 |
| Celeron 633 [native x86 python 3.8.10] | 1 | 1 | 261 |
| Celeron 433 [native x86 python 3.8.10] | 1 | 1 | 275 |
| AMD Turion II Neo N40 | 2 | 2 | 8 000 |
| Raspberry Pi 4 Model B Rev 1.5 [ARM]  | 4 | 4 | 10 000 |
| Core i5 CPU 650 3.20 GHz  | 4 | 4 | 22 000 |
| Celeron G9300 2.80 GHz | 2 | 2 | 30 000 |
| Xeon X3450 2.67 GHz | 8 | 8 | 37 000 |
| AMD Opteron(tm) Processor 2386 SE | 8 | 8 | 44 000 |
| Core-i7 2700K 3.40 GHz | 8 | 8 | 45 000 |
| Core i7-6700HQ 2.60 GHz  | 8 | 8 |  63 000  |
| Core i7-7700K 4.50 GHz  | 8 | 8 |  67 000  |
| Apple Silicon M4 CPU [ARM]  | 10 | 10 |  75 000  |
| Xeon CPU E5-2670 2.60 GHz | 20 | 32 | 140 000 |
| 2x Xeon CPU E5-2667 v4 3.60 GHz  | 32 | 32 | 232 000 |
| 2x AMD EPYC 7502 3.35 GHz | 128 | 128 | 315 000 |
| 2x AMD EPYC 9334 3.90 GHz | 128 | 128 | 640 000 |

##### GPU:

| Видеокарта | CU * WG | Ядрышек | ~ ключей в секунду |
|---|---|---|---|
| GTX 1070 | 15 * 1024 | 15360 | 2 300 000 |
| GTX 1080 Ti | 28 * 1024 | 28672 | 3 200 000 |
| RTX 3060 | 28 * 1024 | 28672 | ??? |
| RTX 5070 | 48 * 1024 | 49152 | ??? |
| H100 NVL | 132 * 1024 | 135168 | 27 800 000 |
| H100 PCIe | 114 * 1024 | 116736 | 24 200 000 |

* Сколько ключей надо перебрать, чтобы найти желаемый ?
  - Можно посчитать мат-ожидание по формуле (N — длина шаблона; шаблон может начинаться в 44 − N позициях
    из 43 изменяемых символов base64):
     C = ( ln(1/(1‑P)) * 64^N ) / ( 44 ‑ N )

     $$ C = \frac{64^{N} \ln \bigl(\frac{1}{1-P}\bigr)}{44 - N} $$

     Таблица оценки числа ключей для поиска с заданной вероятностью успеха P (%):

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


или с нормализацией:

$$ C(N, p) = 2^{256} \left[ 1 - \exp\left( -\frac{64^N \ln \left(\frac{1}{1-p}\right)}{(44 - N) \cdot 2^{256}} \right) \right] $$

* У меня очень старое железо (i686) и питон тоже очень древний (3.6).
  - Запустите CPU-версию с опцией `--debug`;
  - Используйте полученный seed (это секретные данные!) для генерации ключа с помощью `seed-2-openssh-key.py` на более новом оборудовании.


* Это реально 100%-ый вайб-кодинг ?
  - Да. QWEN-Coder-Next 80B/3B

* Что насчёт криптостойкости ?
  - Полагаемся на Ed25519 и функцию Python `os.urandom()`.
