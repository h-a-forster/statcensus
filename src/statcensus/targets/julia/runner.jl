# Evaluate Distributions.jl at the points of a vector file and write a results file
# (docs/VECTORS.md section 3, contract 1). The Julia counterpart of runner.py: it reads the
# language-neutral CSV, prints "statcensus-call <n>" and writes <out>.pending before each
# call (the parent's watchdog turns a hang or a crash into a row), skips finished
# (id, api) pairs on rerun, and ends the file with {"end": n}. Standard library plus the
# env's packages only.
#
# usage: julia --project=ENV runner.jl --vectors FILE.csv --out FILE.jsonl --format binary64
#        --device cpu [--target NAME] [--vectors-sha256 HEX]

using Distributions
using Logging
using Printf
import SpecialFunctions
import StatsFuns

const CONTRACT = 1
const CALL_MARK = "statcensus-call "

# ------------------------------------------------------------------------------ helpers

function parse_args(args)
    a = Dict{String,String}("target" => "", "vectors-sha256" => "", "device" => "cpu",
                            "vectors" => "", "tasks" => "")
    i = 1
    while i <= length(args)
        startswith(args[i], "--") || error("unexpected argument $(args[i])")
        a[args[i][3:end]] = args[i + 1]
        i += 2
    end
    return a
end

"Fields of one RFC 4180 line (quoted fields, doubled quotes; no embedded newlines)."
function csv_fields(line::AbstractString)
    out = String[]
    buf = IOBuffer()
    inq = false
    chars = collect(line)
    i = 1
    while i <= length(chars)
        c = chars[i]
        if inq
            if c == '"'
                if i < length(chars) && chars[i + 1] == '"'
                    write(buf, '"')
                    i += 1
                else
                    inq = false
                end
            else
                write(buf, c)
            end
        elseif c == '"'
            inq = true
        elseif c == ','
            push!(out, String(take!(buf)))
        else
            write(buf, c)
        end
        i += 1
    end
    push!(out, String(take!(buf)))
    return out
end

function jstr(s::AbstractString)
    b = IOBuffer()
    write(b, '"')
    for c in s
        if c == '"'
            write(b, "\\\"")
        elseif c == '\\'
            write(b, "\\\\")
        elseif c < ' '
            @printf(b, "\\u%04x", UInt32(c))
        else
            write(b, c)
        end
    end
    write(b, '"')
    return String(take!(b))
end

jobj(pairs) = "{" * join([jstr(k) * ": " * v for (k, v) in sort(collect(pairs); by=first)], ", ") * "}"

function hexval(x::Real)
    x = Float64(x)
    isnan(x) && return "nan"
    isinf(x) && return x > 0 ? "inf" : "-inf"
    return @sprintf("%a", x)
end

dtype(v) = v isa Float64 ? "float64" : v isa Float32 ? "float32" : lowercase(string(typeof(v)))

"Decode the args column: C99 hex floats, integers, strings."
function decode_args(s::AbstractString)
    out = Dict{String,Any}()
    isempty(s) && return out
    for item in split(s, ";")
        k, v = split(item, "="; limit=2)
        if startswith(v, "0x") || startswith(v, "-0x")
            out[k] = parse(Float64, v)
        else
            n = tryparse(Int, v)
            out[k] = n === nothing ? String(v) : n
        end
    end
    return out
end

# A logger that keeps Warn and above, so a warning becomes the row's "warnings" field.
struct Collect <: AbstractLogger
    msgs::Vector{String}
end
Logging.min_enabled_level(::Collect) = Logging.Warn
Logging.shouldlog(::Collect, args...) = true
Logging.catch_exceptions(::Collect) = true
function Logging.handle_message(l::Collect, level, message, _module, group, id, file, line;
                                kwargs...)
    push!(l.msgs, first(replace(string(level, ": ", message), "\n" => " "), 160))
end

# ------------------------------------------------------------------------------ the APIs

const FN = Dict("cdf" => (cdf, "cdf"), "sf" => (ccdf, "ccdf"),
                "ppf" => (quantile, "quantile"), "isf" => (cquantile, "cquantile"),
                "logcdf" => (logcdf, "logcdf"), "logsf" => (logccdf, "logccdf"),
                "logpdf" => (logpdf, "logpdf"), "logpmf" => (logpdf, "logpdf"))

"The battery 4 distributions with a scale or a location: name and constructor."
function scaled(fam, a)
    fam == "gamma" && return ("Gamma(shape,scale)", Gamma(a["shape"], a["scale"]))
    fam == "expon" && return ("Exponential(scale)", Exponential(a["scale"]))
    fam == "cauchy" && return ("Cauchy(loc,scale)", Cauchy(a["loc"], a["scale"]))
    fam == "laplace" && return ("Laplace(loc,scale)", Laplace(a["loc"], a["scale"]))
    return nothing
end

"(api, thunk) pairs for one vector row."
function apis(function_::AbstractString, a::Dict{String,Any})
    fam, fn = split(function_, ".")
    out = Tuple{String,Function}[]
    if fam == "cp"
        n, k = a["n"], a["k"]
        alpha = haskey(a, "level") ? 1.0 - a["level"] : a["alpha"]  # exact for a level >= 1/2
        if fn == "lower" && k > 0
            push!(out, ("quantile(Beta)", () -> quantile(Beta(Float64(k), Float64(n - k + 1)), alpha / 2)))
        elseif fn == "upper" && k < n
            push!(out, ("cquantile(Beta)", () -> cquantile(Beta(Float64(k + 1), Float64(n - k)), alpha / 2)))
        end
    elseif fam in ("gamma", "expon", "cauchy", "laplace") && haskey(FN, fn)
        f, name = FN[fn]
        dname, _ = scaled(fam, a)
        arg = haskey(a, "x") ? a["x"] : a["p"]
        push!(out, ("$name($dname)", () -> f(scaled(fam, a)[2], arg)))
    elseif fam == "poisson" && fn == "logpmf"
        push!(out, ("logpdf(Poisson)", () -> logpdf(Poisson(a["mu"]), a["k"])))
    elseif fam == "binom"
        f, name = FN[fn]
        push!(out, ("$name(Binomial)", () -> f(Binomial(a["n"], a["p"]), a["k"])))
    elseif fam == "fisher"
        t = parse.(Int, split(a["table"], ","))
        D = Hypergeometric(t[1] + t[2], t[3] + t[4], t[1] + t[3])
        a["alternative"] == "less" && push!(out, ("cdf(Hypergeometric)", () -> cdf(D, t[1])))
        a["alternative"] == "greater" && push!(out, ("ccdf(Hypergeometric)", () -> ccdf(D, t[1] - 1)))
    elseif fam == "ks"
        f, name = FN[fn]
        push!(out, ("$name(KSDist)", () -> f(KSDist(a["n"]), a["d"])))
    elseif fam == "norm" && haskey(a, "scale")
        D = () -> Normal(a["loc"], a["scale"])
        fn == "logpdf" && push!(out, ("logpdf(Normal(loc,scale))", () -> logpdf(D(), a["x"])))
        fn == "cdf" && push!(out, ("cdf(Normal(loc,scale))", () -> cdf(D(), a["x"])))
        fn == "ppf" && push!(out, ("quantile(Normal(loc,scale))", () -> quantile(D(), a["p"])))
    elseif haskey(FN, fn) && fam in ("norm", "t", "chi2", "f", "beta")
        f, name = FN[fn]
        arg = haskey(a, "x") ? a["x"] : a["p"]
        if fam == "norm"
            push!(out, ("$name(Normal)", () -> f(Normal(0.0, 1.0), arg)))
        elseif fam == "t"
            push!(out, ("$name(TDist)", () -> f(TDist(a["df"]), arg)))
        elseif fam == "chi2"
            push!(out, ("$name(Chisq)", () -> f(Chisq(a["df"]), arg)))
        elseif fam == "f"
            push!(out, ("$name(FDist)", () -> f(FDist(a["dfn"], a["dfd"]), arg)))
        else
            push!(out, ("$name(Beta)", () -> f(Beta(a["a"], a["b"]), arg)))
        end
    end
    return out
end

# ------------------------------------------------------------------------------ the run

const PAIR_RE = r"\"api\": (\"(?:[^\"\\\\]|\\\\.)*\").*\"id\": (\"(?:[^\"\\\\]|\\\\.)*\")"

"(id, api) pairs already in the file; a torn last line is dropped."
function done_pairs(path)
    pairs = Set{Tuple{String,String}}()
    complete = false
    isfile(path) || return pairs, complete
    data = read(path, String)
    if !isempty(data) && !endswith(data, "\n")
        data = data[1:something(findlast('\n', data), 0)]
        write(path, data)
    end
    for ln in split(data, "\n"; keepempty=false)
        startswith(ln, "{\"end\"") && (complete = true)
        m = match(PAIR_RE, ln)
        m === nothing || push!(pairs, (unescape_string(m[2][2:end-1]), unescape_string(m[1][2:end-1])))
    end
    return pairs, complete
end

"Version of a loaded (possibly indirect) dependency, or nothing."
function loaded_pkgversion(name::AbstractString)
    for (pkgid, mod) in Base.loaded_modules
        pkgid.name == name && return pkgversion(mod)
    end
    return nothing
end

function main(args)
    a = parse_args(args)
    isempty(a["tasks"]) || (println(stderr, "julia runner: no StRD tasks"); exit(2))
    a["format"] == "binary64" || (println(stderr, "julia runner: binary64 only"); exit(2))
    a["device"] == "cpu" || (println(stderr, "julia runner: cpu only"); exit(2))
    out = a["out"]
    pairs, complete = done_pairs(out)
    complete && return
    lines = readlines(a["vectors"])
    header = csv_fields(lines[1])
    col = Dict(h => i for (i, h) in enumerate(header))
    fh = open(out, "a")
    if filesize(out) == 0
        versions = Dict(
            "julia" => jstr(string(VERSION)),
            "Distributions" => jstr(string(pkgversion(Distributions))),
            "StatsFuns" => jstr(string(pkgversion(StatsFuns))),
            "SpecialFunctions" => jstr(string(pkgversion(SpecialFunctions))),
        )
        rmath_jll = loaded_pkgversion("Rmath_jll")
        if rmath_jll !== nothing
            versions["Rmath_jll"] = jstr(string(rmath_jll))
        end
        os = Sys.iswindows() ? "Windows" : Sys.islinux() ? "Linux" : Sys.isapple() ? "Darwin" : string(Sys.KERNEL)
        meta = Dict(
            "contract" => string(CONTRACT),
            "target" => jstr(isempty(a["target"]) ? "distributionsjl" : a["target"]),
            "adapter" => jstr("distributionsjl"),
            "versions" => jobj(versions),
            "runtime" => jstr("julia " * string(VERSION)),
            "platform" => jstr(os),
            "machine" => jstr(string(Sys.ARCH)),
            "format" => jstr(a["format"]),
            "device" => jstr(a["device"]),
            "device_name" => jstr("cpu"),
            "vectors" => jstr(basename(a["vectors"])),
            "vectors_sha256" => jstr(a["vectors-sha256"]),
        )
        println(fh, "{\"meta\": ", jobj(meta), "}")
        flush(fh)
    end
    pending = out * ".pending"
    n = 0
    for ln in lines[2:end]
        isempty(ln) && continue
        r = csv_fields(ln)
        r[col["format"]] == a["format"] || continue
        pid = r[col["id"]]
        for (api, thunk) in apis(r[col["function"]], decode_args(r[col["args"]]))
            (pid, api) in pairs && continue
            write(pending, jobj(Dict("id" => jstr(pid), "api" => jstr(api))))
            println(CALL_MARK, n)
            flush(stdout)
            n += 1
            lg = Collect(String[])
            rec = Dict("id" => jstr(pid), "api" => jstr(api))
            try
                v = with_logger(() -> thunk(), lg)
                rec["value"] = jstr(hexval(v))
                rec["dtype"] = jstr(dtype(v))
            catch e
                msg = string(nameof(typeof(e)), ": ", sprint(showerror, e))
                rec["error"] = jstr(first(replace(msg, "\n" => " "), 160))
            end
            if !isempty(lg.msgs)
                rec["warnings"] = "[" * join(jstr.(sort(unique(lg.msgs))[1:min(end, 5)]), ", ") * "]"
            end
            println(fh, jobj(rec))
            flush(fh)
            push!(pairs, (pid, api))
        end
    end
    println(fh, "{\"end\": ", length(pairs), "}")
    close(fh)
    isfile(pending) && rm(pending)
end

main(ARGS)
