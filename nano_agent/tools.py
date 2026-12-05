import asyncio
import shlex

DEFAULT_TIMEOUT = 30.0
MAX_OUTPUT_CHARS = 16_000

PASTA_ARGUMENTS = [
    "--quiet",
    "--config-net",
    "--no-map-gw",
    "-4",
    "-a",
    "198.18.0.2",
    "-n",
    "24",
    "-g",
    "198.18.0.1",
    "-D",
    "1.1.1.1",
    "-T",
    "none",
    "-U",
    "none",
    "-t",
    "none",
    "-u",
    "none",
]

BLOCKED_CIDRS = [
    "10.0.0.0/8",
    "100.64.0.0/10",
    "169.254.0.0/16",
    "172.16.0.0/12",
    "192.168.0.0/16",
]

BWRAP_ARGUMENTS = [
    "--unshare-all",
    "--share-net",
    "--die-with-parent",
    "--new-session",
    "--clearenv",
    "--setenv",
    "PATH",
    "/usr/bin:/bin",
    "--setenv",
    "HOME",
    "/tmp",
    "--setenv",
    "TERM",
    "dumb",
    "--ro-bind",
    "/usr",
    "/usr",
    "--symlink",
    "usr/bin",
    "/bin",
    "--symlink",
    "usr/sbin",
    "/sbin",
    "--symlink",
    "usr/lib",
    "/lib",
    "--symlink",
    "usr/lib64",
    "/lib64",
    "--ro-bind-data",
    "3",
    "/etc/resolv.conf",
    "--ro-bind-data",
    "4",
    "/etc/hosts",
    "--ro-bind",
    "/etc/nsswitch.conf",
    "/etc/nsswitch.conf",
    "--ro-bind",
    "/etc/ssl",
    "/etc/ssl",
    "--ro-bind",
    "/etc/pki",
    "/etc/pki",
    "--ro-bind-try",
    "/etc/crypto-policies",
    "/etc/crypto-policies",
    "--ro-bind-try",
    "/etc/ca-certificates",
    "/etc/ca-certificates",
    "--ro-bind-try",
    "/etc/alternatives",
    "/etc/alternatives",
    "--proc",
    "/proc",
    "--dev",
    "/dev",
    "--tmpfs",
    "/tmp",
    "--chdir",
    "/tmp",
]

SANDBOX_SCRIPT = "\n".join(
    [
        *(f"ip route add blackhole {cidr}" for cidr in BLOCKED_CIDRS),
        (
            f"exec bwrap {shlex.join(BWRAP_ARGUMENTS)} "
            '-- /usr/bin/bash -c "$1" '
            '3<<<"nameserver 1.1.1.1\nnameserver 8.8.8.8" '
            '4<<<"127.0.0.1 localhost"'
        ),
    ]
)


async def bash(command: str) -> str:
    "Run a bash command in a sandboxed Linux environment with internet access."
    process = await asyncio.create_subprocess_exec(
        "pasta",
        *PASTA_ARGUMENTS,
        "--",
        "/usr/bin/bash",
        "-c",
        SANDBOX_SCRIPT,
        "_",
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            process.communicate(), timeout=DEFAULT_TIMEOUT
        )
    except TimeoutError:
        process.kill()
        await process.wait()
        return f"Command timed out after {DEFAULT_TIMEOUT:.0f}s."

    stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
    stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
    parts: list[str] = []

    if stdout:
        parts.append(stdout)

    if stderr:
        parts.append(f"stderr:\n{stderr}")

    if process.returncode != 0:
        parts.append(f"exit code: {process.returncode}")

    output = "\n\n".join(parts) or "(no output)"

    if len(output) > MAX_OUTPUT_CHARS:
        return f"{output[:MAX_OUTPUT_CHARS]}\n...(truncated)"

    return output
