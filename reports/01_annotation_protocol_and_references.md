# Iterative Annotation Protocol Paragraph and References

This note records a paper-ready description of our annotation protocol and the ACL/EMNLP-style references that support it.

## Paper-Ready Paragraph

Following common practice in recent ACL/EMNLP dataset construction work, we treated annotation as an iterative schema-development process rather than a one-shot labeling task. We first conducted small pilot annotation rounds to expose ambiguous cases, disagreement patterns, and missing categories. After each round, annotators discussed disagreements, revised label definitions and the hierarchical taxonomy, and added clarifying examples to the guidelines. Once the scheme stabilized, we expanded the annotation batch size while continuing to record edge cases and update the guidelines when necessary. This protocol follows prior work that uses pilot rounds to refine guidelines before main annotation, updates guidelines after annotator discussion, and formalizes evolving codebooks into annotation manuals (Falk and Lapesa, 2023; Robbani et al., 2024; Piper et al., 2023; Arodi et al., 2025; Hou et al., 2021).

## Why These References Support the Protocol

- Falk and Lapesa (2023) use a five-round annotation study: first a pilot to refine guidelines, second a training round, and three subsequent production rounds.
- Robbani et al. (2024) conduct a multi-round pilot study; after each round, annotators compare findings, discuss disagreements, reach consensus, and update guidelines.
- Piper et al. (2023) begin with pilot annotations, create a codebook after the initial round, refine it across later pilot rounds, and formalize it into annotation guidelines.
- Arodi et al. (2025) conduct two pilot annotation rounds before the main annotation phase and refine the pipeline/guidelines based on pilot findings and annotator/expert feedback.
- Hou et al. (2021) use pilot adjudication to reconcile disagreements and identify ambiguities or omissions in guidelines before main annotation.

## ACL-Style References

Neele Falk and Gabriella Lapesa. 2023. StoryARG: a corpus of narratives and personal experiences in argumentative texts. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 2350-2372, Toronto, Canada. Association for Computational Linguistics. https://aclanthology.org/2023.acl-long.132/

Irfan Robbani, Paul Reisert, Surawat Pothong, Naoya Inoue, Camelia Guerraoui, Wenzhi Wang, Shoichi Naito, Jungmin Choi, and Kentaro Inui. 2024. Flee the Flaw: Annotating the Underlying Logic of Fallacious Arguments Through Templates and Slot-filling. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pages 20524-20540, Miami, Florida, USA. Association for Computational Linguistics. https://aclanthology.org/2024.emnlp-main.1142/

Andrew Piper, Richard Jean So, and David Bamman. 2023. Grounding Characters and Places in Narrative Text. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 11723-11736, Toronto, Canada. Association for Computational Linguistics. https://aclanthology.org/2023.acl-long.655/

Akshat Arodi, Adam T. Baki, Martin Takac, Ruini Xue, Thomas Arnold, Kumiko Fukumura, and Christopher Lucas. 2025. MoMentS: A Comprehensive Multimodal Benchmark for Theory of Mind. In *Findings of the Association for Computational Linguistics: EMNLP 2025*. Association for Computational Linguistics. https://aclanthology.org/2025.findings-emnlp.1230/

Yufang Hou, Charles Jochim, Martin Gleize, Francesca Bonin, and Debasis Ganguly. 2021. TDMSci: A Specialized Corpus for Scientific Literature Entity Tagging of Tasks Datasets and Metrics. In *Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume*, pages 707-714, Online. Association for Computational Linguistics. https://aclanthology.org/2021.eacl-main.59/

## BibTeX

```bibtex
@inproceedings{falk-lapesa-2023-storyarg,
  title = "{S}tory{ARG}: a corpus of narratives and personal experiences in argumentative texts",
  author = "Falk, Neele and Lapesa, Gabriella",
  booktitle = "Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
  year = "2023",
  address = "Toronto, Canada",
  publisher = "Association for Computational Linguistics",
  pages = "2350--2372",
  doi = "10.18653/v1/2023.acl-long.132",
  url = "https://aclanthology.org/2023.acl-long.132/"
}

@inproceedings{robbani-etal-2024-flee,
  title = "Flee the Flaw: Annotating the Underlying Logic of Fallacious Arguments Through Templates and Slot-filling",
  author = "Robbani, Irfan and Reisert, Paul and Pothong, Surawat and Inoue, Naoya and Guerraoui, Camelia and Wang, Wenzhi and Naito, Shoichi and Choi, Jungmin and Inui, Kentaro",
  booktitle = "Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing",
  year = "2024",
  address = "Miami, Florida, USA",
  publisher = "Association for Computational Linguistics",
  pages = "20524--20540",
  doi = "10.18653/v1/2024.emnlp-main.1142",
  url = "https://aclanthology.org/2024.emnlp-main.1142/"
}

@inproceedings{piper-etal-2023-grounding,
  title = "Grounding Characters and Places in Narrative Text",
  author = "Piper, Andrew and So, Richard Jean and Bamman, David",
  booktitle = "Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
  year = "2023",
  address = "Toronto, Canada",
  publisher = "Association for Computational Linguistics",
  pages = "11723--11736",
  doi = "10.18653/v1/2023.acl-long.655",
  url = "https://aclanthology.org/2023.acl-long.655/"
}

@inproceedings{arodi-etal-2025-moments,
  title = "{M}o{M}ent{S}: A Comprehensive Multimodal Benchmark for Theory of Mind",
  author = "Arodi, Akshat and Baki, Adam T. and Takac, Martin and Xue, Ruini and Arnold, Thomas and Fukumura, Kumiko and Lucas, Christopher",
  booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2025",
  year = "2025",
  publisher = "Association for Computational Linguistics",
  url = "https://aclanthology.org/2025.findings-emnlp.1230/"
}

@inproceedings{hou-etal-2021-tdmsci,
  title = "{TDMS}ci: A Specialized Corpus for Scientific Literature Entity Tagging of Tasks Datasets and Metrics",
  author = "Hou, Yufang and Jochim, Charles and Gleize, Martin and Bonin, Francesca and Ganguly, Debasis",
  booktitle = "Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume",
  year = "2021",
  address = "Online",
  publisher = "Association for Computational Linguistics",
  pages = "707--714",
  doi = "10.18653/v1/2021.eacl-main.59",
  url = "https://aclanthology.org/2021.eacl-main.59/"
}
```
