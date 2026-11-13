# Distributions.jl (pending)

The runner and environment of the 2026-11-09 study (Distributions.jl 0.25.134, StatsFuns
2.2.1, SpecialFunctions 2.9.1, Julia 1.13.3; the `.sha256` file is the published Julia zip
checksum). `run_julia.jl` reads the study's TSV point list, not the vector format, and
writes TSV, not the results-file contract.

To land it: read `vectors/statcensus-v1/*.csv` (C99 hex literals parse with
`parse(Float64, s)`), write the JSON Lines of `docs/VECTORS.md` section 3, and add an env
entry. Pending because Julia is not installed on the machine that built the first census.
