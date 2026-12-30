#!/usr/bin/env bash
set -euo pipefail
ROOT=.
RT="$ROOT/runtime"
BUILD="$ROOT/build-loom-serve"

# Extract clean -D/-I flags from compile_commands.json once
python3 - << 'PY' > "$RT/.loom_cflags"
import json, shlex
with open('./build-loom-serve/compile_commands.json') as f:
    cc = json.load(f)
for e in cc:
    if e['file'].endswith('/loom/src/loom/serve/service/text/model.c'):
        toks = shlex.split(e['command'])
        out = []
        i = 0
        while i < len(toks):
            t = toks[i]
            if t == '-isystem' and i + 1 < len(toks):
                out.append('-isystem')
                out.append(toks[i+1].replace('<scratch>/helix-desktop/', './'))
                i += 2; continue
            if t.startswith(('-D', '-I')):
                out.append(t.replace('<scratch>/helix-desktop/', './'))
            i += 1
        print(' '.join(out))
        break
PY

# Build link response file directly from build.ninja's loom-serve dependencies
python3 - << 'PY' > "$RT/.loom_link.rsp"
import os
base = './build-loom-serve/'
with open(base + 'build.ninja') as f:
    text = f.read()
idx = text.index('build loom/src/loom/tools/loom-serve/loom-serve:')
end = text.index('\n\n', idx)
hdr = text[idx:end].splitlines()[0]
deps = hdr.split('|')[1].strip().split()
out = []
for p in deps:
    fp = p if p.startswith('/') else base + p
    if not os.path.exists(fp):
        fp2 = fp.replace('<scratch>/helix-desktop/', './', 1)
        if os.path.exists(fp2): fp = fp2
    if os.path.basename(fp) == 'loom-serve.c.o':
        continue
    if fp.endswith(('.a', '.o', '.so')) or '.so.' in fp:
        out.append(fp)
# Add static libamdf fallback if not present
print('\n'.join(out))
PY

CFLAGS="$(cat "$RT/.loom_cflags")"
echo "Compiling loom_bridge.c..."
/usr/lib/llvm/23/bin/clang -O3 -std=gnu11 -fPIC $CFLAGS \
    -I"$RT" \
    -c "$RT/loom_bridge.c" -o "$RT/loom_bridge.o"

echo "Linking $1..."
OUT_BIN="$1"
shift
/usr/lib/llvm/23/bin/clang++ -O3 -pthread \
    "$@" "$RT/loom_bridge.o" \
    -Wl,--start-group @"$RT/.loom_link.rsp" -Wl,--end-group \
    -lvulkan -lwayland-client -lm -ldl -lrt -lpthread -lz -lpng \
    -o "$OUT_BIN"
echo "Built $OUT_BIN"
