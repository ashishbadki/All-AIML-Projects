# Benchmarks

`run_benchmarks.py` is an optional, deterministic microbenchmark harness. It covers one small representative operation from each implemented scientific-computing area, performs warm-up calls, repeats each measurement, and reports the median elapsed time together with Python and operating-system information.

Run it outside normal pull-request checks because timings depend on hardware and system load:

```powershell
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --warmups 2 --repeats 9
```

Benchmark output is not a performance claim and should only be compared between runs made with comparable hardware, interpreter, and benchmark parameters. It does not use NumPy or SciPy.
