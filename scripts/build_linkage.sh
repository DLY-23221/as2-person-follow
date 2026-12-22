#!/usr/bin/env bash
# Optional acceleration. Never compile while processing a live scan.
set -eu
cd -- "$(dirname -- "$0")/.."
src=core/linkage64.cpp
out=build/linkage64.so
if [[ -f "$out" && "$out" -nt "$src" ]]; then exit 0; fi
mkdir -p build
tmp="$(mktemp build/linkage64.XXXXXXXX)"
trap 'rm -f -- "$tmp"' EXIT
c++ -std=c++17 -O3 -fPIC -shared "$src" -o "$tmp"
mv -f -- "$tmp" "$out"
