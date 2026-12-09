using SmoreFit
using Documenter
using DocumenterTiers

DocMeta.setdocmeta!(SmoreFit, :DocTestSetup, :(using SmoreFit); recursive=true)

makedocs(;
    modules=[SmoreFit],
    authors="Daniel Bergman <danielrbergman@gmail.com> and contributors",
    sitename="SmoreFit.jl",
    # Named here rather than read from the git origin, so a checkout whose origin is not
    # GitHub (a local clone, a fork) still builds.
    repo=Remotes.GitHub("drbergman-lab", "SmoreFit.jl"),
    format=Documenter.HTML(;
        canonical="https://drbergman-lab.github.io/SmoreFit.jl",
        edit_link="main",
        assets=tierAssets(@__DIR__),   # also checks the tier blocks of every page
    ),
    pages=[
        "Home" => "index.md",
        "Manual" => [
            "Building a posterior" => "man/posterior.md",
            "Bridges and box scores" => "man/bridges.md",
            "Identifiability gate and elbow threshold" => "man/gate.md",
            "The result object" => "man/results.md",
            "Interior queries" => "man/interior.md",
        ],
        "Extending" => [
            "A custom gate" => "extend/custom_gate.md",
        ],
        "API reference" => "api.md",
        "Developers" => [
            "Architecture" => "dev/architecture.md",
        ],
    ],
    # man/posterior.md builds the example that the other guide pages continue from
    # (see "How the docs examples are wired" in docs/src/dev/architecture.md).
    expandfirst=["man/posterior.md"],
    checkdocs=:exports,
)

deploydocs(;
    repo="github.com/drbergman-lab/SmoreFit.jl",
    devbranch="main",
    push_preview=true,   # a pull request from a branch of this repository gets a preview site
)
