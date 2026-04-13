#!/bin/bash
DIR="$(dirname "$0")"
cd "$DIR"

declare -A papers
papers=(
  ["01_UCMCTrack.pdf"]="https://arxiv.org/pdf/2312.08952"
  ["02_SORT.pdf"]="https://arxiv.org/pdf/1602.00763"
  ["03_OC-SORT.pdf"]="https://arxiv.org/pdf/2203.14360"
  ["04_ByteTrack.pdf"]="https://arxiv.org/pdf/2110.06864"
  ["05_BoTrack_C-BIoU.pdf"]="https://arxiv.org/pdf/2308.00728"
  ["06_StrongSORT.pdf"]="https://arxiv.org/pdf/2202.13514"
  ["07_DanceTrack_Dataset.pdf"]="https://arxiv.org/pdf/2111.14690"
  ["08_MHT_Revisited.pdf"]="https://arxiv.org/pdf/1503.01177"
  ["09_Lifted_Disjoint_Paths.pdf"]="https://arxiv.org/pdf/2006.14550"
  ["10_Network_Flow_MOT.pdf"]="https://arxiv.org/pdf/1504.02340"
  ["11_Learning_to_Track_Decision.pdf"]="https://arxiv.org/pdf/1412.6604"
  ["12_Multicut_MOT.pdf"]="https://arxiv.org/pdf/1608.05404"
  ["13_MOTChallenge_Benchmark.pdf"]="https://arxiv.org/pdf/2010.07548"
  ["14_Social_LSTM.pdf"]="https://arxiv.org/pdf/1508.06576"
  ["15_Trajectron++.pdf"]="https://arxiv.org/pdf/2001.03093"
  ["16_Social_GAN.pdf"]="https://arxiv.org/pdf/1803.10892"
  ["17_Kalman_Filter_Survey.pdf"]="https://arxiv.org/pdf/1910.03558"
  ["18_DeepSORT.pdf"]="https://arxiv.org/pdf/1703.07402"
  ["19_FairMOT.pdf"]="https://arxiv.org/pdf/2004.01888"
  ["20_SparseTrack.pdf"]="https://arxiv.org/pdf/2306.05238"
  ["21_MotionTrack.pdf"]="https://arxiv.org/pdf/2303.10404"
  ["22_Hybrid-SORT.pdf"]="https://arxiv.org/pdf/2308.00783"
)

for name in "${!papers[@]}"; do
  if [ ! -f "$name" ]; then
    echo "Downloading $name..."
    wget -q -O "$name" "${papers[$name]}" 2>&1
  else
    echo "Already exists: $name"
  fi
done
echo "Done."
