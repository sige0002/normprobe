from time import perf_counter

start = perf_counter()
import sys

from normprobe.cli import main

res = main(sys.argv[1:])
print("elapsed", round(perf_counter() - start, 5))
sys.exit(res)
