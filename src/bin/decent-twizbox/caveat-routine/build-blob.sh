#!/usr/bin/env bash
# Build the caveat routine and extract it into blob/caveat.blob + blob/entry_offset,
# refusing if the image isn't the flat, self-contained code the broker expects.
# Needs the repo's pinned nightly (rust-toolchain) with rust-src, and the LLVM
# tools (`rustup component add llvm-tools`, or system llvm-*).
set -euo pipefail
cd "$(dirname "$0")"

cargo build --release
elf=target/x86_64-unknown-none/release/caveat-routine

tool() {
    local name=$1
    if command -v "llvm-$name" >/dev/null; then echo "llvm-$name"; return; fi
    local sysroot; sysroot=$(rustc --print sysroot)
    local found; found=$(find "$sysroot" -name "llvm-$name" -type f 2>/dev/null | head -1)
    [ -n "$found" ] && { echo "$found"; return; }
    echo "missing llvm-$name (rustup component add llvm-tools)" >&2; exit 1
}
READELF=$(tool readelf); OBJCOPY=$(tool objcopy); NM=$(tool nm); OBJDUMP=$(tool objdump)

# 1. No relocations of any kind: everything must already be resolved.
if "$READELF" -rW "$elf" | grep -q "Relocation section"; then
    "$READELF" -rW "$elf"; echo "FAIL: the image has relocations" >&2; exit 1
fi
# 2. Only one allocated section, .text (code + constants).
sections=$("$READELF" -SW "$elf" | sed 's/\[ */[/' | awk '$0 ~ /\] \./ && $0 ~ / A/ {print $2}' | sort -u | tr '\n' ' ')
if [ "$sections" != ".text " ]; then
    echo "FAIL: allocated sections are [$sections], expected only .text" >&2; exit 1
fi
# 3. The entry is the very first byte.
entry=$("$NM" "$elf" | awk '$3 == "caveat_entry" {print $1}')
if [ -z "$entry" ] || [ $((16#$entry)) -ne 0 ]; then
    echo "FAIL: caveat_entry is at 0x$entry, expected 0" >&2; exit 1
fi
# 4. No absolute addresses baked into the code (movabs of an address, or
#    a 32-bit absolute memory operand) -- only RIP-relative. The one exception
#    is loading exactly RECORD_MAGIC, FILE_MAGIC or DELETED_MAGIC (src/main.rs),
#    which are 64-bit constants, not addresses.
magics='0x(74777a6272656364|74777a6266696c65|74777a6264656164)'
if "$OBJDUMP" -d --no-show-raw-insn -M intel "$elf" | grep -E "movabs|ptr \[0x" \
    | grep -vE "movabs[[:space:]]+r[a-z0-9]+, $magics\$"; then
    echo "FAIL: absolute addressing found (above)" >&2; exit 1
fi

"$OBJCOPY" -O binary --only-section=.text "$elf" blob/caveat.blob
printf '0x0\n' > blob/entry_offset
echo "OK: blob/caveat.blob ($(wc -c < blob/caveat.blob) bytes), entry 0x0"
