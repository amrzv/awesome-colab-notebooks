import re
from collections import Counter, defaultdict
from datetime import datetime
from json import load
from pathlib import Path
from urllib.parse import unquote, urlparse
from matplotlib import font_manager
from numpy import asarray, mean, median
from PIL import Image
from pypistats import overall, recent
from tqdm import tqdm
from wordcloud import WordCloud
from pipeline_io import atomic_write_text
from data.link_rules import canonical_doi_url, is_googleblog_url, is_huggingface_url, is_readthedocs_url, normalize_project_links

BADGES = {image.stem for image in Path("images").glob("*.svg")}
CONFERENCE_IN_URL = re.compile(r"(?<![a-z])(?:icml|iclr)(?![a-z])", re.IGNORECASE | re.ASCII)
TOP_K = 20
Y = 2


def read_json(filepath: str):
    with open(filepath, "r", encoding="utf-8") as f:
        return load(f)


def load_projects() -> list[dict]:
    return read_json("data/data.json")


def load_courses() -> list[dict]:
    return read_json("data/courses.json")


def load_all_entries() -> list[dict]:
    return load_courses() + load_projects()


def colab_url(url: str) -> str:
    return f"[![Open In Colab](images/colab.svg)]({url})"


def doi_url(url: str) -> str:
    canonical = canonical_doi_url(url)
    if not canonical:
        return f"<{url}>"
    doi = canonical.removeprefix("https://doi.org/")
    return f"[![](https://api.juleskreuer.eu/citation-badge.php?doi={doi})]({canonical})"


def git_url(url: str) -> str:
    repo = "/".join(url.split("com/")[1].split("/")[:2])
    return f"[![](https://img.shields.io/github/stars/{repo}?style=social)]({url})"


def pypi_url(package: str, period: str = "dm") -> str:
    return f"[![](https://img.shields.io/pypi/{period}/{package}?style=flat&logo=pypi&label=%E2%80%8D&labelColor=f7f7f4&color=006dad)](https://pypi.org/project/{package}/)"


def infer_link_key(url: str, name_hint: str | None = None) -> str | None:
    if is_huggingface_url(url):
        return "hf"
    if canonical_doi_url(url):
        return "doi"
    if is_googleblog_url(url):
        return "blog"
    if is_readthedocs_url(url):
        return "docs"
    if isinstance(name_hint, str) and name_hint.strip():
        return name_hint.strip().casefold()

    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path = parsed.path.lower()
    if host.startswith("www."):
        host = host[4:]

    candidates: list[str] = []
    if host == "github.com":
        candidates.append("git")
    if host == "doi.org":
        candidates.append("doi")
    conference = CONFERENCE_IN_URL.search(unquote(url))
    if conference:
        candidates.append(conference.group().lower())
    if host in {"youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}:
        candidates.append("yt")
    if host == "arxiv.org":
        candidates.append("arxiv")
    if host == "kaggle.com":
        candidates.append("kaggle")
    if host.endswith("medium.com"):
        candidates.append("medium")
    if host in {"meta.com", "ai.meta.com"}:
        candidates.append("meta")
    if host in {"discord.gg", "discord.com"}:
        candidates.append("discord")
    if host in {"hub.docker.com", "docker.com"}:
        candidates.append("docker")
    if host.startswith("docs."):
        candidates.append("docs")
    if host == "pytorch.org":
        candidates.append("pt")
    if host == "paperswithcode.com":
        candidates.append("pwc")
    if host == "pypi.org":
        candidates.append("pypi")
    if host.endswith("reddit.com"):
        candidates.append("reddit")
    if host.endswith("slack.com"):
        candidates.append("slack")
    if host.endswith("tensorflow.org"):
        candidates.append("tf")
    if host in {"twitter.com", "x.com"}:
        candidates.append("twitter")
    if host.endswith("wikipedia.org"):
        candidates.append("wiki")
    if host.endswith("deepmind.com"):
        candidates.append("deepmind")
    if host.endswith("neurips.cc") or host.endswith("nips.cc"):
        candidates.append("neurips")
    if path.endswith(".pdf"):
        candidates.append("pdf")

    always_keep = {"doi", "git", "icml", "iclr"}
    for key in candidates:
        if key in always_keep or key in BADGES:
            return key
    return None


def normalize_authors(project: dict) -> list[tuple[str, str | None]]:
    raw_authors = project.get("authors", project.get("author", []))
    if not isinstance(raw_authors, (list, tuple)):
        return []

    authors: list[tuple[str, str | None]] = []
    for author in raw_authors:
        if isinstance(author, dict):
            name = author.get("name")
            url = author.get("url")
            if isinstance(name, str) and name.strip():
                authors.append((name, url if isinstance(url, str) and url.strip() else None))
        elif isinstance(author, (list, tuple)) and author and isinstance(author[0], str):
            url = author[1] if len(author) >= 2 else None
            authors.append((author[0], url if isinstance(url, str) and url.strip() else None))
    return authors


def get_link_tuples(project: dict) -> list[tuple[str | None, str]]:
    out: list[tuple[str | None, str]] = []
    for link in normalize_project_links(project.get("links", [])):
        if isinstance(link, str):
            out.append((infer_link_key(link), link))
        elif isinstance(link, dict) and isinstance(link.get("url"), str):
            out.append((infer_link_key(link["url"], link.get("name")), link["url"]))
    return out


def get_first_link(project: dict, key: str) -> str | None:
    for link_key, link_url in get_link_tuples(project):
        if link_key == key:
            return link_url
    return None


def get_git_name_stars(git_link: tuple[str, int]) -> tuple[str, int]:
    url, stars = git_link
    idx = url.index("/", 19) + 1
    idx = url.find("/", idx)
    name = url[:idx] if idx != -1 else url
    return name, stars


def parse_link(link_tuple: tuple[str | None, str], height: int = 20) -> str:
    name, url = link_tuple
    if name in {"icml", "iclr"}:
        return f"[{name.upper()}]({url})"
    if name in BADGES:
        return f'[<img src="images/{name}.svg" alt="{name}" height={height}/>]({url})'
    label = name if isinstance(name, str) else url
    return f"[{label}]({url})"


def parse_author(author: tuple[str, str | None]) -> str:
    name, url = author
    return f"[{name}]({url})" if url else name


def parse_authors(authors: list[tuple[str, str | None]], num_of_visible: int) -> str:
    if len(authors) == 0:
        return ""
    if len(authors) == 1:
        return parse_author(authors[0])
    if len(authors) <= num_of_visible + 1:
        return "<ul>" + " ".join(f"<li>{parse_author(author)}</li>" for author in authors) + "</ul>"
    return "<ul>" + " ".join(f"<li>{parse_author(author)}</li>" for author in authors[:num_of_visible]) + "</ul><details><summary>others</summary><ul>" + " ".join(f"<li>{parse_author(author)}</li>" for author in authors[num_of_visible:]) + "</ul></details>"


def escape_markdown_table_cell(value: object) -> str:
    """Render a scalar safely inside a Markdown pipe-table cell."""
    if value is None:
        return ""
    text = re.sub(r"\r\n?|\n", " ", str(value))
    return text.replace("|", r"\|")


def parse_links(links: list[tuple[str | None, str]]) -> str:
    if len(links) == 0:
        return ""

    dct: dict[str | None, list[str]] = defaultdict(list)
    for name, url in links:
        dct[name].append(url)

    line = ""
    if "doi" in dct:
        line += doi_url(dct.pop("doi")[0]) + " "
    if "git" in dct:
        line += git_url(dct["git"][0]) + " "
        if len(dct["git"]) == 1:
            dct.pop("git")
        else:
            dct["git"].pop(0)
    if len(dct) == 0:
        return line

    ordered_names = sorted((name for name in dct if name is not None), key=lambda n: n.casefold()) + ([None] if None in dct else [])
    return line + "<ul>" + "".join(("<li>" + ", ".join(f"[{idx}]({url})" for idx, url in enumerate(dct[name], start=1)) + "</li>" if name is None else "<li>" + ", ".join(parse_link((name, url)) for url in dct[name]) + "</li>") for name in ordered_names) + "</ul>"


def get_top_authors(top_k: int) -> tuple[str, int]:
    global TOP_K
    authors: list[tuple[str, str | None]] = []
    num_of_authors: list[int] = []
    for project in load_all_entries():
        normalized = normalize_authors(project)
        authors.extend(normalized)
        num_of_authors.append(len(normalized))
    cnt = Counter(authors)
    most_common = cnt.most_common()
    limit = min(max(top_k, 0), len(most_common))
    idx = limit
    if limit:
        contributions = most_common[limit - 1][1]
    else:
        contributions = None
    while idx < len(most_common) and most_common[idx][1] == contributions:
        idx += 1
    num_of_visible = max(1, int(min(mean(num_of_authors), median(num_of_authors)))) if num_of_authors else 1
    TOP_K = idx
    return "<ul>" + " ".join(f"<li>{parse_author(author)}</li>" for author, _ in most_common[:idx]) + "</ul>", num_of_visible


def get_top_repos(top_k: int) -> str:
    repos: dict[str, int] = {}
    for project in load_all_entries():
        git_link = get_first_link(project, "git")
        stars = project.get("stars")
        if isinstance(git_link, str) and isinstance(stars, int):
            name, value = get_git_name_stars((git_link, stars))
            repos[name] = value
    repos_sorted = sorted(repos.items(), key=lambda f: f[1], reverse=True)[:top_k]
    return "<ul>" + " ".join(f"<li>{url.split('com/')[1].split('/')[1]}\t{git_url(url)}</li>" for url, _ in repos_sorted) + "</ul>"


def generate_cloud() -> None:
    def get_font_path(font_name: str = "Comic Sans MS"):
        for path in font_manager.findSystemFonts(fontext="ttf"):
            font = font_manager.FontProperties(fname=path)
            if font_name in font.get_name():
                return path
        return None

    # Black pixels in the Colab logo are available for word placement.
    with Image.open(Path(__file__).parent / "images" / "colab-mask.png") as image:
        mask = asarray(image.convert("L"))
    text = " ".join(" ".join([str(p.get("name") or ""), str(p.get("description") or "")]) for p in load_all_entries())
    wc = WordCloud(mask=mask, collocation_threshold=10, background_color="#0d1117", colormap="plasma", font_path=get_font_path())
    wc.generate(text)
    atomic_write_text("images/cloud.svg", wc.to_svg())


def get_top_papers(top_k: int) -> str:
    papers: dict[str, tuple[str, int]] = {}
    for project in load_all_entries():
        doi_link = get_first_link(project, "doi")
        citations = project.get("citations")
        if isinstance(doi_link, str) and isinstance(citations, int):
            if doi_link not in papers or citations > papers[doi_link][1]:
                papers[doi_link] = (project.get("name", ""), citations)
    repos = sorted([(name, url, citations) for url, (name, citations) in papers.items()], key=lambda f: f[2], reverse=True)[:top_k]
    return "<ul>" + " ".join(f"<li>{name}\t{doi_url(url)}</li>" for name, url, _ in repos) + "</ul>"


def get_best_of_the_best(authors: str, packages: list[tuple[str, int, int]], top_k: int) -> str:
    packages_str = "<ul>" + " ".join(f"<li>{package}\t{pypi_url(package)}</li>" for package, _, _ in sorted(packages, key=lambda p: p[2], reverse=True)[:top_k]) + "</ul>"
    return f"""| authors | repositories | papers | packages |
|---|---|---|---|
| {authors} | {get_top_repos(top_k)} | {get_top_papers(top_k)} | {packages_str} |"""


def generate_table(data: list[dict], num_visible_authors: int) -> list[str]:
    colabs = sorted(
        data,
        key=lambda project: project.get("update") if isinstance(project.get("update"), (int, float)) else 0,
        reverse=True,
    )
    to_write = [
        "| name | description | authors | links | colaboratory | update |",
        "|------|-------------|:--------|:------|:------------:|:------:|",
    ]
    for line in colabs:
        update_ts = line.get("update")
        values = (
            line.get("name"),
            line.get("description"),
            parse_authors(normalize_authors(line), num_visible_authors),
            parse_links(get_link_tuples(line)),
            colab_url(line.get("colab", "")),
            datetime.fromtimestamp(update_ts).strftime("%d.%m.%Y") if isinstance(update_ts, (int, float)) else "",
        )
        to_write.append("| " + " | ".join(escape_markdown_table_cell(value) for value in values) + " |")
    return to_write


def split_projects_by_recent_years(projects: list[dict], years: int = Y) -> tuple[list[dict], list[dict]]:
    min_recent_year = datetime.now().year - years + 1
    recent_projects: list[dict] = []
    archived_projects: list[dict] = []

    for project in projects:
        timestamp = project.get("update")
        year = datetime.fromtimestamp(float(timestamp)).year
        if year >= min_recent_year:
            recent_projects.append(project)
        else:
            archived_projects.append(project)

    return recent_projects, archived_projects


def get_pypi_downloads(engine: str = "pypistats") -> list[tuple[str, int, int]]:
    packages: set[str] = set()
    for project in load_all_entries():
        for key, url in get_link_tuples(project):
            if key == "pypi":
                package = url.rstrip("/").split("/")[-1]
                if package:
                    packages.add(package)
    package_names = sorted(packages, key=str.casefold)
    if not package_names:
        return []

    if engine == "bigquery":
        from google.cloud import bigquery

        def get_query(date_filtering: str) -> str:
            return f"""
            SELECT
                file.project,
                COUNT(*) AS num_downloads
            FROM
                `bigquery-public-data.pypi.file_downloads`
            WHERE
                file.project IN UNNEST(@packages)
                AND DATE(timestamp) BETWEEN {date_filtering}
            GROUP BY
                file.project
            """

        client = bigquery.Client()
        job_config = bigquery.QueryJobConfig(query_parameters=[bigquery.ArrayQueryParameter("packages", "STRING", package_names)])
        last_month = "DATE_SUB(DATE_TRUNC(CURRENT_DATE(), MONTH), INTERVAL 1 MONTH) AND DATE_SUB(DATE_TRUNC(CURRENT_DATE(), MONTH), INTERVAL 1 DAY)"
        total = "DATE_SUB(CURRENT_DATE(), INTERVAL 1 YEAR) AND CURRENT_DATE()"
        query_last_month = client.query(get_query(last_month), job_config=job_config)
        query_total = client.query(get_query(total), job_config=job_config)
        res_last_month = {row.project: row.num_downloads for row in query_last_month.result()}
        res_total = {row.project: row.num_downloads for row in query_total.result()}

        return [(package, res_last_month.get(package, 0), res_total.get(package, 0)) for package in package_names]
    res: list[tuple[str, int, int]] = []
    for package in tqdm(package_names):
        recent_stats = recent(package, format="pandas")
        overall_stats = overall(package, format="pandas")
        last_month_downloads = recent_stats.last_month.item()
        total_downloads = overall_stats.query('category == "Total"').downloads.item()
        res.append((package, last_month_downloads, total_downloads))
    return res


def _relative_growth(current: int, previous: int | None) -> float:
    """Return a safe current/previous score for a tracked counter.

    A zero baseline is treated as one so a newly growing project can still
    trend, while a missing baseline receives no growth score for this cycle.
    """
    if previous is None:
        return 0.0
    return current / max(previous, 1)


def get_trending(packages: list[tuple[str, int, int]], top_k: int):
    old_stars = read_json("data/stars.json")
    old_citations = read_json("data/citations.json")
    new_stars: dict[str, int] = {}
    new_citations: dict[str, tuple[str, int]] = {}

    for project in load_all_entries():
        git_link = get_first_link(project, "git")
        doi_link = get_first_link(project, "doi")
        stars = project.get("stars")
        citations = project.get("citations")
        if isinstance(git_link, str) and isinstance(stars, int):
            name, value = get_git_name_stars((git_link, stars))
            new_stars[name] = value
        if isinstance(doi_link, str) and isinstance(citations, int):
            new_citations[project.get("name", "")] = (doi_link, citations)

    trending_repos = sorted(
        new_stars,
        key=lambda url: _relative_growth(new_stars[url], old_stars.get(url)),
        reverse=True,
    )[:top_k]
    trending_papers = sorted(
        new_citations,
        key=lambda name: _relative_growth(
            new_citations[name][1],
            old_citations[name][1] if name in old_citations else None,
        ),
        reverse=True,
    )[:top_k]
    trending_packages = sorted(packages, key=lambda p: p[1] / max((p[2] - p[1]), 1), reverse=True)[:top_k]

    repos_str = "<ul>" + " ".join(f"<li>{url.split('com/')[1].split('/')[1]}\t{git_url(url)}</li>" for url in trending_repos) + "</ul>"
    papers_str = "<ul>" + " ".join(f"<li>{name}\t{doi_url(new_citations[name][0])}</li>" for name in trending_papers) + "</ul>"
    packages_str = "<ul>" + " ".join(f"<li>{package}\t{pypi_url(package, period='dw')}</li>" for package, _, _ in trending_packages) + "</ul>"

    return f"""| repositories | papers | packages |
|---|---|---|
| {repos_str} | {papers_str} | {packages_str} |"""


def generate_markdown(years: int = Y):
    courses = load_courses()
    projects = load_projects()
    recent_projects, archived_projects = split_projects_by_recent_years(projects, years=years)
    top_authors, num_visible_authors = get_top_authors(TOP_K)
    packages = get_pypi_downloads()
    to_write = [
        "[![Hits](https://hits.sh/github.com/amrzv/awesome-colab-notebooks.svg)](https://hits.sh/github.com/amrzv/awesome-colab-notebooks/)",
        "![awesome-colab-notebooks](https://count.getloli.com/get/@awesome-colab-notebooks?theme=rule34)\n",
        "[![Word Cloud](images/cloud.svg)](images/cloud.svg)",
        "\nThe page might not be rendered properly. Please open [README.md](https://github.com/amrzv/awesome-colab-notebooks/blob/main/README.md) file directly",
        "# Awesome colab notebooks collection for ML experiments",
        "## Trending",
        get_trending(packages, TOP_K),
        "## Courses",
        "<details>\n<summary>COURSES</summary>\n",
        *generate_table(courses, num_visible_authors),
        "\n</details>\n",
        f"## Projects",
        "<details>\n<summary>PROJECTS</summary>\n",
        *generate_table(recent_projects, num_visible_authors),
        "\n</details>\n",
        "## [README2.md](README2.md)",
        "# Best of the best",
        get_best_of_the_best(top_authors, packages, TOP_K),
        "\n[![GitHub stars over time](https://api.star-history.com/chart?repos=amrzv/awesome-colab-notebooks&type=date)](https://www.star-history.com/?repos=amrzv%2Fawesome-colab-notebooks&type=date)",
        "\n(generated by [generate_markdown.py](generate_markdown.py) based on [data/data.json](data/data.json) and [data/courses.json](data/courses.json))",
    ]
    atomic_write_text("README.md", "\n".join(to_write))

    readme2 = [
        *generate_table(archived_projects, num_visible_authors),
    ]
    atomic_write_text("README2.md", "\n".join(readme2))


def main():
    generate_cloud()
    generate_markdown()


if __name__ == "__main__":
    main()
