# Genetic Programming Symbolic Regression

Repository for executing rustGP-based tree-GP-like optimization on some benchmark datasets.

## Installation


```sh
git clone https://github.com/MaLeLab/rustgp.git
git clone https://github.com/lurovi/scaling-law-rustgp.git
mv rustgp/src scaling-law-rustgp/
mv rustgp/Cargo.toml scaling-law-rustgp/
cd scaling-law-rustgp
cargo build --release --features vectorized,float32
```

## Execution

Several scripts are available in the 'scripts' folder. Among them, the script 'run_rustgp.sh' enables executing a single run of rustgp on the available datasets, which must be downloaded separately given their size.

