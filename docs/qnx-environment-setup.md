# QNX OS 8.0 Environment Setup Guide (Windows + WSL2 + QEMU)

This guide covers setting up a complete QNX OS 8.0 development and target environment on a Windows host using **WSL2 (Ubuntu 24.04)**, **QNX SDP 8.0**, **QEMU with KVM**, and **QNX `onnxruntime` (`1.24.4-r0`)**.

> **Note:** QNX supports Windows hosts natively, but WSL2 + Ubuntu is recommended because cross-compiling, CMake workflows, and open-source porting are significantly smoother on Linux.

---

## Architecture

```text
Windows Host / IDE
  └── WSL2 (Ubuntu 24.04 + QNX SDP 8.0: qcc / cmake / unpack_qemu_image.sh)
        └── ssh / scp (-i ~/.ssh/qnx-target -P 2222) ──▶ QNX OS 8.0 VM (QEMU x86_64 + KVM)
```

---

## Step 0: System Requirements

- Windows 10 (recent build) or Windows 11
- Hardware virtualization enabled in BIOS/UEFI (Intel VT-x or AMD-V)
- ~30 GB free disk space
- 16 GB RAM recommended (8 GB is tight when running QEMU with 8 GB allocated)

---

## Step 1: Obtain a QNX SDP 8.0 License

1. Open the **QNX Everywhere** portal on [qnx.com](https://www.qnx.com/) and create a **myQNX** account.
2. Request the **non-commercial QNX SDP 8.0 license**; a license key will be sent to your email.
3. Log in at `qnx.com` and download **QNX Software Center for Linux hosts** (a `.run` installer).

---

## Step 2: Install WSL2 + Ubuntu 24.04 & Enable Nested KVM

In **PowerShell (Administrator)**:

```powershell
wsl --install -d Ubuntu-24.04
```

Reboot if prompted, create your Linux user, and verify that WSL2 is active (`VERSION 2`):

```powershell
wsl -l -v
```

Enable nested virtualization on Windows 11/WSL2 so `/dev/kvm` is exposed inside Ubuntu (`%UserProfile%\.wslconfig`):

```ini
[wsl2]
nestedVirtualization=true
```

Apply by running `wsl --shutdown` in PowerShell, then reopen Ubuntu.

---

## Step 3: Install QNX Software Center (inside Ubuntu)

Copy the downloaded `.run` installer from your Windows `Downloads` folder into your Linux home directory and run it:

```bash
cd "$HOME"
cp /mnt/c/Users/<windows-user>/Downloads/qnx-setup-<version>-linux.run .
chmod +x qnx-setup-<version>-linux.run
./qnx-setup-<version>-linux.run
```

Accept the license agreement. The default installation path is `$HOME/qnx/qnxsoftwarecenter`.

---

## Step 4: Install QNX SDP 8.0

Install QNX SDP 8.0 (`qnx800`) into `~/qnx800` using the QNX Software Center CLI:

```bash
export USER_NAME="your-myqnx-username"
export PASSWORD="your-myqnx-password"
export LICENSE_KEY="your-license-key"

~/qnx/qnxsoftwarecenter/qnxsoftwarecenter_clt \
  -myqnx.user "$USER_NAME" \
  -myqnx.password "$PASSWORD" \
  -cleanInstall \
  -mirrorBaseline qnx800 \
  -installBaseline com.qnx.qnx800 \
  -destination ~/qnx800
```

> **Optional (GUI):** The GUI installer also works under WSLg if you install `sudo apt install -y default-jre libswt-gtk-4-java`.

---

## Step 5: Verify the Toolchain

Source the SDP environment script and invoke `qcc`:

```bash
source ~/qnx800/qnxsdp-env.sh
qcc
```

Expected output:

```text
cc: no files to process
```

You must run `source ~/qnx800/qnxsdp-env.sh` in every new shell session, or append it to `~/.bashrc` so it loads automatically.

---

## Step 6: Install QEMU and KVM Dependencies

Inside Ubuntu:

```bash
sudo apt update
sudo apt install -y qemu-system-x86 bridge-utils net-tools openssh-client
sudo usermod -aG kvm "$USER"
```

*(Optional — only needed if using `mkqnximage --run` with `virbr0` networking: `sudo apt install -y libvirt-clients libvirt-daemon-system`, enable `systemd=true` in `/etc/wsl.conf`, and join group `libvirt`.)*

Restart your WSL2 terminal so the `kvm` group membership takes effect and verify `/dev/kvm` exists (`ls -l /dev/kvm`).

> **ARM64 (`aarch64le`) targets:** Also install `qemu-system-arm`.

---

## Step 7: Unpack, Build, and Run the QNX 8.0 QEMU Image (`run-qsti-8g-fast.sh`)

We use the **QNX Software Target Image (QSTI)** for `x86_64`, unpacked from `~/qnx800/images/qemu` and booted with a dedicated launcher script (`run-qsti-8g-fast.sh`).

### 7.1 First-Time Image Unpack & Launcher Script Creation

1. Source the SDP environment and unpack the QSTI image:

   ```bash
   source ~/qnx800/qnxsdp-env.sh
   cd ~/qnx800/images/qemu
   ./unpack_qemu_image.sh
   ```

   This generates the bootable kernel image (`output/ifs.bin`) and virtual disk (`output/disk-qemu.vmdk`) inside `~/qnx800/images/qemu/qemu`.

2. Enter the unpacked directory and create `run-qsti-8g-fast.sh`:

   ```bash
   cd ~/qnx800/images/qemu/qemu

   cat << 'EOF' > run-qsti-8g-fast.sh
   #!/usr/bin/env bash
   qemu-system-x86_64 \
     -smp 6,sockets=1,cores=6,threads=1 \
     --enable-kvm \
     --cpu host,host-phys-bits-limit=39 \
     -m 8G \
     -drive file=output/disk-qemu.vmdk,if=ide,id=drv0,cache=writeback,aio=threads \
     -netdev user,id=net0,hostfwd=tcp::2222-:22,hostfwd=tcp::8080-:8080 \
     -device virtio-net-pci,netdev=net0,mac=52:54:00:cf:bf:ed \
     -pidfile output/qemu.pid \
     -kernel output/ifs.bin \
     -serial mon:stdio \
     -object rng-random,filename=/dev/urandom,id=rng0 \
     -device virtio-rng-pci,rng=rng0 \
     -vga none \
     -device virtio-vga-gl \
     -display sdl,gl=on
   EOF

   chmod +x run-qsti-8g-fast.sh
   ```

   *(Tip: Replace `-vga none -device virtio-vga-gl -display sdl,gl=on` with `-nographic` when running headless over SSH/WSL2 without a GUI window.)*

### 7.2 Booting and Managing the Image Every Time

Use `run-qsti-8g-fast.sh` every time you start the QNX 8.0 QEMU target:

```bash
cd ~/qnx800/images/qemu/qemu
./run-qsti-8g-fast.sh
```

- **Networking & SSH:** `hostfwd=tcp::2222-:22` forwards local port `2222` on WSL2/Windows to SSH port `22` on the QNX VM, and `hostfwd=tcp::8080-:8080` forwards port `8080`.
- **Persistent disk:** Installed `apk` packages and `/data/home/qnxuser/models` persist in `output/disk-qemu.vmdk` across reboots.
- **Stopping the VM:** Run `shutdown` inside the QNX shell, or terminate the QEMU process using `output/qemu.pid`.
- **Rebuilding / resetting the image:** Re-run `./unpack_qemu_image.sh` in `~/qnx800/images/qemu` (resets `output/disk-qemu.vmdk`), then boot again with `./run-qsti-8g-fast.sh`.

---

## Step 8: Configure Passwordless SSH & Run Hello World

On the QSTI QEMU image, the default SSH user is `qnxuser` on port `2222`.

1. **Generate and install an SSH key once (from WSL2 Ubuntu):**

   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/qnx-target -N ""
   ssh-copy-id -i ~/.ssh/qnx-target.pub -p 2222 qnxuser@127.0.0.1
   ```

2. **Verify passwordless SSH & cross-compile Hello World:**

   ```bash
   source ~/qnx800/qnxsdp-env.sh
   ssh -i ~/.ssh/qnx-target -p 2222 qnxuser@127.0.0.1 "uname -a && pidin info"

   cat > hello.c <<'EOF'
   #include <stdio.h>
   int main(void) {
       puts("Hello from QNX 8.0!");
       return 0;
   }
   EOF

   qcc -Vgcc_ntox86_64 hello.c -o hello        # use -Vgcc_ntoaarch64le for ARM64
   scp -i ~/.ssh/qnx-target -P 2222 hello qnxuser@127.0.0.1:/tmp/
   ssh -i ~/.ssh/qnx-target -p 2222 qnxuser@127.0.0.1 "/tmp/hello"
   ```

---

## Step 9: QNX `apk` ONNX Runtime (`1.24.4-r0`), C-API Sysroot & Laya Model Staging

1. **Install ONNX Runtime (`1.24.4-r0`) inside the QNX VM** *(run via `sudo` or root serial console)*:

   ```sh
   apk search onnx
   sudo apk add onnxruntime onnxruntime-dev
   ```

2. **Pull QNX ORT headers and shared libraries into a WSL2 sysroot (`~/qnx-ort-sysroot`):**

   > **Important ABI Note:** QNX's `apk` package `libonnxruntime.so.1.24.4` is linked against LLVM `libc++.so.1` / `libc++abi.so.1`, whereas SDP 8.0 `q++` links `libstdc++.so.6` (or `libc++.so.2`). Mixing C++ standard libraries in one binary segfaults at runtime. Always compile **`ort_c_worker`** with **`qcc` + `onnxruntime_c_api.h`** (pure C API) to isolate the ABI boundary cleanly.

   ```bash
   mkdir -p ~/qnx-ort-sysroot/include ~/qnx-ort-sysroot/lib
   scp -i ~/.ssh/qnx-target -P 2222 -r qnxuser@127.0.0.1:/usr/include/onnxruntime ~/qnx-ort-sysroot/include/
   scp -i ~/.ssh/qnx-target -P 2222 qnxuser@127.0.0.1:/usr/lib/libonnxruntime* ~/qnx-ort-sysroot/lib/
   ```

3. **Verify pure-C ORT compilation & stage Laya model dir + `:8081` SSH tunnel:**

   ```bash
   # Pure-C ORT smoke test with qcc
   source ~/qnx800/qnxsdp-env.sh
   mkdir -p /tmp/qnx-bin
   qcc -Vgcc_ntox86_64 -I~/qnx-ort-sysroot/include/onnxruntime ort_c_test.c \
     -L~/qnx-ort-sysroot/lib -Wl,--allow-shlib-undefined -lonnxruntime -lm -o /tmp/qnx-bin/ort_c_test

   # Create persistent model folders on QNX VM & forward :18081 -> QNX :8081 for host curl / UI
   ssh -i ~/.ssh/qnx-target -p 2222 qnxuser@127.0.0.1 "mkdir -p /data/home/qnxuser/models/laya"
   ssh -f -N -L 18081:127.0.0.1:8081 -p 2222 -i ~/.ssh/qnx-target qnxuser@127.0.0.1
   ```

---

## Troubleshooting

- **No `/dev/kvm` in WSL2:** Add `nestedVirtualization=true` under `[wsl2]` in `%UserProfile%\.wslconfig`, run `wsl --shutdown` in PowerShell, and confirm hardware virtualization is enabled in BIOS/UEFI. Without `/dev/kvm`, QEMU falls back to slow software TCG emulation.
- **Permission denied on `/dev/kvm`:** Confirm your user is in the `kvm` group (`groups`) and restart the WSL2 terminal after `sudo usermod -aG kvm "$USER"`.
- **Slow builds:** Keep repositories, `~/qnx800`, and build directories inside the WSL2 Linux filesystem (`~/`), not under `/mnt/c/`.
- **QEMU display window:** Wait until QNX Screen has finished starting before maximizing or resizing the QEMU window (or use `-nographic`).
