```@meta
CurrentModule = SmoreFit
```

# SmoreFit

Documentation for [SmoreFit](https://github.com/drbergman-lab/SmoreFit.jl).

## Installation

SmoreFit requires Julia 1.10.10 or later. It is registered in the [BergmanLabRegistry](https://github.com/drbergman-lab/BergmanLabRegistry), which you add once per Julia installation together with Julia's General registry (Julia adds General by itself only when no other registry is installed). In the Julia REPL, press `]` to enter the package manager, then run:

```
pkg> registry add General
pkg> registry add https://github.com/drbergman-lab/BergmanLabRegistry
pkg> add SmoreBase SmoreFit
```

`add Smore` instead installs [Smore.jl](https://github.com/drbergman-lab/Smore.jl), which brings SmoreBase.jl, SmoreFit.jl and SmoreGSA.jl together (`using Smore` loads all three); SmoreFit.jl can also be installed on its own, as above, with [SmoreBase.jl](https://github.com/drbergman-lab/SmoreBase.jl) next to it because SmoreFit works on SmoreBase's types (`using SmoreBase, SmoreFit`).

```@index
```

```@autodocs
Modules = [SmoreFit]
```
