# Third-party material and attribution

The MIT licence in `LICENSE` applies to the authors' original software and reproduction documentation. It does not relicense the following materials or the scientific supplement. Upstream licence texts are in `licenses/`.

- **ETTh1 and ETTm1:** ETDataset, provided by Haoyi Zhou and collaborators, https://github.com/zhouhaoyi/ETDataset . Original CSV files are distributed without alteration under **CC BY-ND 4.0** (`licenses/ETDataset-CC-BY-ND-4.0.txt`). The runtime normalizes observations in memory. No licence to distribute adapted ETT datasets is asserted. Cite Zhou et al., *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting*, AAAI 2021, https://doi.org/10.1609/aaai.v35i12.17325 .
- **ElectricityLoadDiagrams20112014:** Artur Trindade, UCI Machine Learning Repository, 2015, https://doi.org/10.24432/C58C86 . Distributed under **CC BY 4.0**. The bundled hourly array is modified by the deterministic aggregation and preprocessing implemented in the artifact; it is not the original UCI archive.
- **Jena weather:** Max Planck Institute for Biogeochemistry, Jena, https://www.bgc-jena.mpg.de/wetter/weather_data.html . Original 2020 and 2021 weather archives are retained under **CC BY 4.0**. Runtime preprocessing is described by the supplied code.
- **Chronos-Bolt-small:** Amazon, https://huggingface.co/amazon/chronos-bolt-small . The pretrained checkpoint and configuration retain **Apache License 2.0**. The upstream model card is included as `licenses/Chronos-model-card.md`; the checkpoint is unmodified. Cite Ansari et al., *Chronos: Learning the Language of Time Series*, https://arxiv.org/abs/2403.07815 .

Python dependencies are installed separately and retain their respective licences. Scientific measurements and author-trained compact-model checkpoints are study outputs. No manuscript template, figure-design assets or editorial files are part of this software package.
