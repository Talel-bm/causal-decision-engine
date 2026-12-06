"""Pinned dataset sources. Hashes and sizes were measured in T-002."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    url: str
    filename: str
    sha256: str


DATASETS: dict[str, DatasetSpec] = {
    "hillstrom": DatasetSpec(
        url="http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
        filename="hillstrom.csv",
        sha256="0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece",
    ),
    # The official go.criteo.net link returns 404 (T-002); this is Criteo's own HF account.
    "criteo": DatasetSpec(
        url="https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz",
        filename="criteo-research-uplift-v2.1.csv.gz",
        sha256="2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc",
    ),
}
