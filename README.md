# Awesome Visual Large Language Models (VLLMs)

[![Browse the online library](https://img.shields.io/badge/Website-Browse%20library-2563EB?logo=githubpages&logoColor=white)](https://jackyfl.github.io/awesome-VLLMs/)
[![Survey on arXiv](https://img.shields.io/badge/arXiv-2501.02765-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2501.02765)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-238636?logo=github&logoColor=white)](#contributors)
[![GitHub stars](https://img.shields.io/github/stars/JackYFL/awesome-VLLMs?style=flat&label=Stars&color=E3A008)](#star-history)

[Original paper list](ARCHIVE.md) · [News](#news) · [Citation](#citation) · [Contributors](#contributors) · [Star History](#star-history)

This collection accompanies our survey of visual large language models for general-purpose and specialized applications. It organizes papers, datasets, and benchmarks around three objectives — **visual understanding**, **visual generation**, and **interaction & tool use**.

A paper can appear under several tasks. For example, you can find **InternVLA-A1** through embodied perception, video generation, or robotic manipulation. Select **World models** to explore related work across tasks and domains.

**[Browse the library online](https://jackyfl.github.io/awesome-VLLMs/)** or download the repository and open [index.html](index.html) locally. Search, filters, saved papers, and CSV export all work offline.

[![The VLLM library with task filters, search, and links to papers and code](assets/explorer.png)](https://jackyfl.github.io/awesome-VLLMs/)

<details>
<summary>Survey overview figure</summary>

![Overview of the development of vision-language models](assets/VLM_revolution.png)

</details>

<details>
<summary>Using the filters and reading the annotations</summary>

- **Taxonomy** groups tasks by objective. Choose a task or topic to start browsing.
- **New additions** shows works added since the original directory. **Latest update only** selects the most recent batch, which can include older papers. Open a title to see why it was included.
- **Multi-objective** shows works that cover at least two objectives. To find a particular combination, select the objectives and check **Match all selected objectives**.
- **Most stars** sorts by the GitHub star count of each linked repository. Entries sharing a repository have the same count. Open an entry to see the snapshot date. A blank count means the repository or its star count is unavailable.
- **Saved** keeps a reading list in this browser. **Export CSV** downloads all matching entries, including those on later pages.

The survey covers work available by July 31, 2025. The library also tracks subsequent work. Its [original directory](ARCHIVE.md) contained 468 rows representing 452 distinct entries. Objective counts overlap, and some general surveys fall outside all three objectives.

| Dimension | What it describes |
| --- | --- |
| Composition | Whether visual tokens enter the language model directly or a modular system coordinates separate models |
| Input and output | Representations consumed and produced in the selected task |
| Domain | The intended setting, such as medicine, driving or user interfaces |
| Workflow role | Perception, prediction, planning, execution or generation |
| Interaction protocol | Fixed input, an open-loop sequence or decisions informed by outcomes |
| Evidence regime | Offline evaluation, simulation, physical trials or external validation |
| Entry type | Model, system or benchmark, plus surveys, studies, datasets and resources for the broader directory |

Dates use the first arXiv submission when available. A venue can reflect a later publication. Original rows remain accessible from the detail view. Legacy tags draw on directory headings, paper metadata and selected survey examples. Missing labels are unannotated. Protocol, composition and evidence coverage is partial. Source links from the old directory have only been partially checked.

</details>

## News

- **2026-12-22** · Introduced a searchable web library with multi-label filters. We added 89 works to the original collection, bringing it to **541 entries**. The latest 57 cover topics including vision-language-action models, reasoning, and interactive evaluation.
- **2026-02-23** · Added three papers on explaining VLLM predictions. Thanks to [Ruoyu](https://github.com/RuoyuChen10)!
- **2025-07-28** · Added five papers on autonomous driving, visual generation, and video understanding.

<details>
<summary>Earlier updates (2024–2025)</summary>

- **2025-04-25** · Added eleven papers on complex reasoning, face analysis, video understanding, and medical applications.
- **2025-04-18** · Added three papers on complex reasoning.
- **2025-04-12** · Added one paper each on complex reasoning and efficiency.
- **2025-03-20** · Added eleven papers and one repository on complex reasoning.
- **2025-03-10** · Added three papers on complex reasoning, efficiency, and face analysis.
- **2025-03-06** · Added one paper on complex reasoning.
- **2025-03-02** · Added two complex reasoning projects, [R1-V](https://github.com/Deep-Agent/R1-V) and [VLM-R1](https://github.com/om-ai-lab/VLM-R1).
- **2025-02-23** · Added one video-to-action paper and one vision-to-text paper.
- **2025-02-01** · Added four video-to-text papers.
- **2025-01-22** · Added one video-to-text paper.
- **2025-01-17** · Added three video-to-text papers. Thanks to [Enxin](https://github.com/Espere-1119-Song)!
- **2025-01-14** · Added two complex reasoning papers and one video-to-text paper.
- **2025-01-13** · Added a survey of vision foundation models.
- **2025-01-12** · Added a paper on efficient multimodal large language models.
- **2025-01-09** · Added a survey of efficient multimodal large language models.
- **2025-01-07** · Released [our survey](https://arxiv.org/pdf/2501.02765) and added papers on tool management.
- **2025-01-06** · Added a survey of operating system agents and introduced the complex reasoning category.
- **2025-01-04** · Updated the general-domain and egocentric video collections. Thanks to [Wentao](https://github.com/Cogito2012)!
- **2025-01-02** · Added papers on interpretability. Thanks to [Ruoyu](https://github.com/RuoyuChen10)!
- **2024-12-15** · Released the original VLLM applications reading list.

</details>

## Citation

If you use the survey in your research, please cite the paper.

```bibtex
@article{li2025visual,
  title={Visual Large Language Models for Generalized and Specialized Applications},
  author={Li, Yifan and Lai, Zhixin and Bao, Wentao and Tan, Zhen and Dao, Anh and Sui, Kewei and Shen, Jiayi and Liu, Dong and Liu, Huan and Kong, Yu},
  journal={arXiv preprint arXiv:2501.02765},
  year={2025}
}
```

## Contributors

Thank you to everyone who has contributed papers, corrected links, and improved the annotations. To suggest a paper or fix an entry, [open a pull request](https://github.com/JackYFL/awesome-VLLMs/compare). You can also [browse pending contributions](https://github.com/JackYFL/awesome-VLLMs/pulls).

<a href="https://github.com/JackYFL/awesome-VLLMs/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=JackYFL/awesome-VLLMs&amp;max=500&amp;columns=24" alt="Contributors to Awesome VLLMs">
</a>

<details>
<summary>How to add papers and maintain the library</summary>

- Edit [data/catalog.js](data/catalog.js) for migrated records. The `rows` array points to line numbers in the unchanged archive.
- Add records in [data/additions.js](data/additions.js) using the same JSON object format as neighboring entries. Keep the `window.ADDITIONS =` wrapper. Use an arXiv ID or a short stable lowercase ID, an HTTPS paper URL and a brief `note`. Leave unknown optional fields out. Use existing labels where possible.
- For an existing paper, add tags to its entry. Keep alternate names in `aliases`. Search, filter counts and collection counts derive from the two data files.
- Give all papers in a new selection the same integer `batch`, one higher than the previous selection. Omitted values count as batch 1. The latest update filter selects the highest batch number, independent of publication date.
- Run `python3 scripts/check_catalog.py` to check IDs, titles, links, dates, tags and archive coverage offline. This checks URL syntax and does not contact remote sites.
- Run `python3 scripts/update_stars.py` to refresh [the offline star counts](data/stars.js) using the public GitHub API and curl. It retains the previous value and date for any repository it cannot refresh. Rebuild the standalone HTML after updating.
- Run `python3 scripts/export_html.py` to produce a standalone HTML copy in the parent folder. An optional file path selects a different destination.

To preview the site on a local server, run `python3 -m http.server 8765 --bind 127.0.0.1` from the repository root and open [the library](http://127.0.0.1:8765/).

</details>

## Star History

<a href="https://star-history.com/#JackYFL/awesome-VLLMs&amp;Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=JackYFL/awesome-VLLMs&amp;type=Date&amp;theme=dark">
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=JackYFL/awesome-VLLMs&amp;type=Date">
    <img alt="GitHub stars over time for JackYFL/awesome-VLLMs" src="https://api.star-history.com/svg?repos=JackYFL/awesome-VLLMs&amp;type=Date" width="100%">
  </picture>
</a>
