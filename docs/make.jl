using SmoreFit
using Documenter

include("journal.jl")   # regenerates docs/src/dev/journal.md and checks tier order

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
        assets=["assets/tiers.css", "assets/tiers.js"],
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
            "Journal" => "dev/journal.md",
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
)
