#!/bin/bash
# BodySim OSP environment setup (Codespaces / devcontainer).
#
# Fixes vs the previous version:
#  - apt-get update now runs BEFORE any install. The old script installed
#    first; on a fresh container that fails and `set -e` aborted the whole
#    setup at step 1, silently leaving no R, no .NET and no Python packages.
#  - R comes from CRAN's Debian repository, not Debian's own r-base:
#    ospsuite 12.4.3 declares "Depends: R (>= 4.4)" and Debian ships older R.
#  - ospsuite-R is pinned to v12.4.3, the version the OSP bridge was
#    validated on. "@*release" now resolves to v13.x (untested major).
#    Override with: OSPSUITE_REF=v13.0.1 bash .devcontainer/setup.sh
#  - rSharp pinned to v1.2.3 (.NET 8). rSharp v2.x needs .NET 10 and
#    makes ospsuite 12.4.3 fail to load ("No .NET 10 runtime was found").
#  - libicu-dev added (.NET needs ICU on Linux).
#  - Verification fails loudly if R < 4.4 or any component is missing.
set -euo pipefail

OSPSUITE_REF="${OSPSUITE_REF:-v12.4.3}"
RSHARP_REF="${RSHARP_REF:-v1.2.3}"   # dotnet8; v2.x needs .NET 10

echo "========================================"
echo " BodySim OSP Environment Setup"
echo " ospsuite-R ref: ${OSPSUITE_REF}   rSharp ref: ${RSHARP_REF}"
echo "========================================"

# ── Step 1: System dependencies + R >= 4.4 from CRAN ─────────────────
echo "[1/5] Installing system dependencies and R (CRAN repo)..."
. /etc/os-release
CODENAME="${VERSION_CODENAME:-bookworm}"
echo "      Debian codename: ${CODENAME}"

sudo apt-get update -qq
sudo apt-get install -y -qq --no-install-recommends \
  ca-certificates gnupg dirmngr wget

# CRAN Debian repo signing key (Johannes Ranke), per CRAN's Debian instructions
CRAN_KEY=95C0FAF38DB3CCAD0C080A7BDC78B2DDEABC47B7
GNUPGHOME="$(mktemp -d)"; export GNUPGHOME
gpg --batch --keyserver keyserver.ubuntu.com --recv-keys "${CRAN_KEY}"
gpg --batch --armor --export "${CRAN_KEY}" \
  | sudo tee /etc/apt/trusted.gpg.d/cran_debian_key.asc >/dev/null
rm -rf "${GNUPGHOME}"; unset GNUPGHOME
echo "deb https://cloud.r-project.org/bin/linux/debian ${CODENAME}-cran40/" \
  | sudo tee /etc/apt/sources.list.d/cran-r.list >/dev/null

sudo apt-get update -qq
sudo apt-get install -y -qq \
  r-base r-base-dev \
  libcurl4-openssl-dev libssl-dev libxml2-dev \
  libfontconfig1-dev libharfbuzz-dev libfribidi-dev \
  libfreetype6-dev libpng-dev libtiff5-dev libjpeg-dev \
  libuv1-dev libsodium-dev libicu-dev
echo "      $(R --version | head -1) installed."

# ── Step 2: .NET 8 (required by rSharp/.NET bridge in ospsuite) ───────
echo "[2/5] Installing .NET 8..."
wget -q https://dot.net/v1/dotnet-install.sh -O /tmp/dotnet-install.sh
chmod +x /tmp/dotnet-install.sh
/tmp/dotnet-install.sh --channel 8.0 --install-dir "$HOME/.dotnet"
export DOTNET_ROOT="$HOME/.dotnet"
export PATH="$PATH:$HOME/.dotnet"
grep -q 'DOTNET_ROOT=' ~/.bashrc || {
  echo 'export DOTNET_ROOT=$HOME/.dotnet' >> ~/.bashrc
  echo 'export PATH=$PATH:$HOME/.dotnet' >> ~/.bashrc
}
echo "      .NET $(dotnet --version) installed."

# ── Step 3: Core Python packages ──────────────────────────────────────
# Only what the engine + bridge import. Do NOT pip install the root
# requirements.txt here: it is a full environment freeze (torch + CUDA,
# several GB) and is not needed for the OSP bridge.
echo "[3/5] Installing core Python packages..."
pip install -q \
  numpy scipy pandas rdkit \
  requests fastapi uvicorn \
  pydantic tqdm rich \
  rpy2==3.6.7
echo "      Done."

# ── Step 4: R packages (plumber + ospsuite) ───────────────────────────
# ospsuite's own DESCRIPTION pulls rSharp, ospsuite.utils, tlf and
# ospsuite.plots via Remotes. Needs .NET (Step 2) and GITHUB_PAT
# (Codespaces provides GITHUB_TOKEN) to avoid GitHub rate limits.
echo "[4/5] Installing R packages (10-20 min — compiling from source)..."
sudo DOTNET_ROOT="$HOME/.dotnet" \
     PATH="$PATH:$HOME/.dotnet" \
     GITHUB_PAT="${GITHUB_TOKEN:-}" \
     OSPSUITE_REF="${OSPSUITE_REF}" \
     RSHARP_REF="${RSHARP_REF}" \
Rscript -e "
options(repos = 'https://cloud.r-project.org', warn = 1)
install.packages(c('remotes', 'plumber', 'jsonlite', 'fs'), quiet = TRUE)
cat('  base R packages: OK\n')
# rSharp MUST be installed first and pinned: ospsuite's DESCRIPTION asks
# for rSharp@*release, which is now v2.x and requires .NET 10. ospsuite
# v12.4.3 is built for .NET 8, matching rSharp v1.2.3 (dotnet8).
# upgrade='never' below stops the ospsuite install from replacing it.
remotes::install_github(
  paste0('Open-Systems-Pharmacology/rSharp@', Sys.getenv('RSHARP_REF')),
  upgrade = 'never', force = TRUE, quiet = FALSE)
cat('  rSharp:', as.character(packageVersion('rSharp')), 'OK\n')
remotes::install_github(
  paste0('Open-Systems-Pharmacology/OSPSuite-R@', Sys.getenv('OSPSUITE_REF')),
  upgrade = 'never', quiet = FALSE)
library(ospsuite)
cat('  ospsuite-R:', as.character(packageVersion('ospsuite')), 'OK\n')
"

# ── Step 5: PKSIM_INSTALLATION_DIR ────────────────────────────────────
echo "[5/5] Configuring PKSIM_INSTALLATION_DIR..."
OSP_PATH=$(Rscript -e "cat(system.file(package='ospsuite'))" 2>/dev/null || echo "")
if [ -n "$OSP_PATH" ]; then
  export PKSIM_INSTALLATION_DIR="$OSP_PATH"
  grep -q 'PKSIM_INSTALLATION_DIR=' ~/.bashrc || \
    echo "export PKSIM_INSTALLATION_DIR=$OSP_PATH" >> ~/.bashrc
  echo "      PKSIM_INSTALLATION_DIR=$OSP_PATH"
else
  echo "      WARNING: ospsuite package path not found — set PKSIM_INSTALLATION_DIR manually."
fi

# ── Verification (fails the script if anything is missing) ───────────
echo ""
echo "========================================"
echo " Verifying installation..."
echo "========================================"
echo -n "Python packages: "; python3 -c "import numpy, scipy, pandas, rdkit, requests, rpy2; print('OK')"
echo -n ".NET runtime:    "; dotnet --version
echo -n "R version:       "; Rscript -e "v <- getRversion(); cat(as.character(v), '\n'); if (v < '4.4') stop('R >= 4.4 required by ospsuite')"
echo -n "rSharp:          "; Rscript -e "cat('v', as.character(packageVersion('rSharp')), '\n', sep='')"
echo -n "ospsuite-R:      "; Rscript -e "library(ospsuite); cat('v', as.character(packageVersion('ospsuite')), '\n', sep='')"
echo -n "plumber:         "; Rscript -e "library(plumber); cat('v', as.character(packageVersion('plumber')), '\n', sep='')"
echo -n "Template pkml:   "; Rscript -e "p <- system.file('extdata/Aciclovir.pkml', package='ospsuite'); if (!nzchar(p)) stop('Aciclovir.pkml missing'); cat('OK\n')"
echo ""
echo "========================================"
echo " Setup complete. Open a NEW terminal (or: source ~/.bashrc)."
echo "========================================"