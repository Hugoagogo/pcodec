#!/usr/bin/env python3
"""Decode a standalone .pco file with the official library, for CrossValidationTests.

    pip install pcodec
    PCO_VERIFIER=/path/to/verify_pco.py dotnet test

Prints a value per line; floats as the unsigned integer with the same bits.
"""
import sys

from pcodec import standalone

path = sys.argv[1].split("=", 1)[1]  # --verify=<path>
with open(path, "rb") as file:
    values = standalone.simple_decompress(file.read())
if values is not None:
    if values.dtype.kind == "f":
        values = values.view(f"u{values.dtype.itemsize}")
    print("\n".join(map(str, values.tolist())))
