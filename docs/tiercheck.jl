# Checks the order of tier blocks on every page under docs/src. Included from
# make.jl before makedocs.
#
# Within a section, tier blocks must appear shallowest first. A reader who
# steps up a tier should find the new material below what they were already
# reading, never spliced in above it.

const TIER_SRC   = joinpath(@__DIR__, "src")
const TIER_ORDER = ["brief", "full", "dev"]
const TIER_BLOCK = r"^!!!\s+tier([a-z]+)"

function check_tier_order(path)
    problems = String[]
    infence = false
    section = "(top of file)"
    prev = nothing
    for (n, line) in enumerate(readlines(path))
        s = strip(line)
        if startswith(s, "```")
            infence = !infence
            continue
        end
        infence && continue
        if startswith(s, "#")
            section = strip(lstrip(s, '#'))
            prev = nothing
            continue
        end
        m = match(TIER_BLOCK, s)
        m === nothing && continue
        tier = String(m[1])
        rank = findfirst(==(tier), TIER_ORDER)
        if rank === nothing
            push!(problems, "$path:$n: unknown tier block tier$tier " *
                            "(the tiers are brief, full, dev)")
        elseif prev === nothing || rank >= prev[1]
            prev = (rank, tier)
        else
            push!(problems, "$path:$n: tier$tier appears after tier$(prev[2]) " *
                            "under \"$section\" — tier blocks go shallowest " *
                            "first (brief, full, dev)")
        end
    end
    return problems
end

function check_tiers(; srcroot = TIER_SRC)
    paths = String[]
    for (root, _, files) in walkdir(srcroot), file in files
        endswith(file, ".md") && push!(paths, joinpath(root, file))
    end
    sort!(paths)
    for path in paths, problem in check_tier_order(path)
        @warn problem     # change @warn to error to fail the build on this
    end
    return nothing
end

check_tiers()
