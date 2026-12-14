# MkDocs guide agent

Ask a question about MkDocs, inspect the passages behind the answer, or request a configuration example that uses today's date. This local FastAPI app uses LangGraph, Ollama and two tools. It follows [sections 9, 14 and 15 of the agents lab](https://github.com/halimo22/agents-lab/blob/main/agents_rag_lab.ipynb).

![LangGraph agent with conditional tool calls and a return edge](graph.svg)

## Run locally

Use Python 3.10, Git and a running [Ollama](https://ollama.com/) service. From the project root, create a virtual environment with `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```bash
python -m pip install -r requirements.txt
ollama pull qwen3:4b-instruct
git clone --depth 1 https://github.com/mkdocs/mkdocs.git
python retrieval.py
python run.py
```

Open [the app](http://127.0.0.1:8766/) or [interactive API docs](http://127.0.0.1:8766/docs). Send `{"question":"How do I add a page to the navigation?"}` to `POST /ask` for the answer, ordered calls, arguments and full results. Expand each tool in the UI to see sources and scores.

On Windows, after setup, double-click `Start MkDocs.cmd` to open the app in your browser. This launcher uses port 8878 by default and selects a free port if needed. Try “Show a screenshot of the dark image” to see the original MkDocs screenshot inline. Click the image to open it at full size.

The initial setup downloads Qwen and three ONNX encoders. FastEmbed caches weights alongside the generated indexes in `.cache/`. Keep the working directory fixed. Rebuild and restart after changing the guides. To reproduce this run, use the following commands before indexing if the shallow clone has advanced.

```bash
git -C mkdocs fetch --depth 1 origin 2862536793b3c67d9d83c33e0dd6d50a791928f8
git -C mkdocs checkout --detach FETCH_HEAD
```

## 1. Chunking

[retrieval.py](retrieval.py) reads all nine [user-guide Markdown files](https://github.com/mkdocs/mkdocs/tree/2862536793b3c67d9d83c33e0dd6d50a791928f8/docs/user-guide). It splits at ATX headings outside fenced code and repeats the full heading path in each embedding. This keeps short settings such as `copyright` searchable even when the body omits the key.

Within a section, paragraphs are packed up to 240 MiniLM tokens including the heading. Oversized blocks split at tokenizer offsets. The budget leaves room below the 256-token limit. Repeating headings avoids duplicating whole paragraphs. This run produced **146 chunks**. Very long examples may span chunks, and directives such as the CLI reference are indexed as Markdown source without running MkDocs plugins.

## 2. Cleaning

In prose, strip HTML tags, common link destinations and reference definitions, admonition markers, inline backticks, bold markers and horizontal rules. Keep link labels and normalize repeated whitespace so markup contributes fewer irrelevant tokens. Keep fenced code contents and indentation so YAML examples remain useful. Store the source filename, heading and commit-specific URL separately.

## 3. Embeddings

- **Guide text** uses [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), a compact 384-dimensional encoder that runs on CPU.
- **Images** use the paired CLIP ViT-B/32 [vision](https://huggingface.co/Qdrant/clip-ViT-B-32-vision) and [text](https://huggingface.co/Qdrant/clip-ViT-B-32-text) encoders. The build embeds pixels from ten PNGs and one rasterized SVG in [docs/img](https://github.com/mkdocs/mkdocs/tree/2862536793b3c67d9d83c33e0dd6d50a791928f8/docs/img). A screenshot or diagram query searches that 512-dimensional space and displays the top image from the bundled screenshots. Explicit dark or light requests prioritize the matching theme screenshot. Expand the search results to see the original links and cosine scores. Qwen receives metadata, so it cannot inspect individual pixels.

## 4. Vector search

FAISS `IndexFlatIP` performs exact search. L2-normalizing both sides makes the inner product equal cosine similarity. Higher scores rank first. Separate indexes keep CLIP and MiniLM vectors independent. Each search returns up to three neighbors per requested modality. This small corpus fits in memory and needs no database server.

## 5. Sample retrieval

| Request | Top guide match | Cosine |
|---|---|---:|
| Add a page | Configure Pages and Navigation | 0.5498 |
| Today's date | No retrieval | — |
| Current-year copyright | Configuration → Project information → copyright | 0.4915 |
| Greeting | No retrieval | — |

Expand the passages in section 7 or inspect [traces.json](traces.json). The weaker copyright hits illustrate why the top three are evidence candidates. Only the first directly describes the setting. In a separate CLIP search for `dark theme screenshot`, the color toggle ranked first (0.3128) and the dark theme screenshot second (0.2841).

## 6. LangGraph agent

[agent.py](agent.py) builds the graph pictured above. [graph.mmd](graph.mmd) is LangGraph's own Mermaid export. Each request starts with a fresh message state. Explicit MkDocs keywords and date phrases trigger rule-based tool selection. Other requests go to Qwen with both tools bound. The conditional edge ends direct replies or sends calls to a ToolNode. It can execute both calls in one round. Qwen then writes the answer from the results with tool calling disabled to prevent loops.

- `search_mkdocs_docs(query)` returns ranked guide excerpts and, for visual requests, image links.
- `get_time(timezone)` uses Python zoneinfo to return the local ISO timestamp with UTC offset. Specify an IANA zone such as `Asia/Tokyo`. The default is `Africa/Cairo`.

The keyword rules can miss indirect wording. Use explicit setting names and IANA zones for best results.

## 7. Recorded agent traces

These are live local runs from 14 December 2026. Run `python samples.py` to regenerate the JSON and Mermaid files, then `python -m unittest -v` to check the recorded routes against the rebuilt index. The README preserves the original run. Dates and model wording can change.

### Docs only — How do I add a page to the navigation?

- `search_mkdocs_docs(query="nav navigation configuration How do I add a page to the navigation?")`

<details>
<summary>Retrieved context · all three passages in rank order</summary>

**1. [Writing your docs > File layout > Configure Pages and Navigation](https://github.com/mkdocs/mkdocs/blob/2862536793b3c67d9d83c33e0dd6d50a791928f8/docs/user-guide/writing-your-docs.md) · 0.5498**

````text
The above example will result in two navigation items being created at the top
level and with their titles inferred from the contents of the Markdown file or,
if no title is defined within the file, of the file name. To override the title
in the nav setting add a title right before the filename.

nav:
  - Home: index.md
  - About: about.md

Note that if a title is defined for a page in the navigation, that title will be
used throughout the site for that page and will override any title defined
within the page itself.

Navigation sub-sections can be created by listing related pages together under a
section title. For example:

nav:
  - Home: index.md
  - User Guide:
    - Writing your docs: writing-your-docs.md
    - Styling your docs: styling-your-docs.md
  - About:
    - License: license.md
    - Release Notes: release-notes.md
````

**2. [Writing your docs > File layout > Configure Pages and Navigation](https://github.com/mkdocs/mkdocs/blob/2862536793b3c67d9d83c33e0dd6d50a791928f8/docs/user-guide/writing-your-docs.md) · 0.5482**

````text
The nav configuration setting in your mkdocs.yml file
defines which pages are included in the global site navigation menu as well as
the structure of that menu. If not provided, the navigation will be
automatically created by discovering all the Markdown files in the
documentation directory. An automatically created
navigation configuration will always be sorted alphanumerically by file name
(except that index files will always be listed first within a sub-section). You
will need to manually define your navigation configuration if you would like
your navigation menu sorted differently.

A minimal navigation configuration could look like this:

nav:
  - index.md
  - about.md

All paths in the navigation configuration must be relative to the docs_dir
configuration option. If that option is set to the default value, docs, the
source files for the above configuration would be located at docs/index.md and
docs/about.md.
````

**3. [Customizing Your Theme > Using the theme custom_dir > Overriding Template Blocks](https://github.com/mkdocs/mkdocs/blob/2862536793b3c67d9d83c33e0dd6d50a791928f8/docs/user-guide/customizing-your-theme.md) · 0.5261**

````text
* site_meta: Contains meta tags in the document head.
* htmltitle: Contains the page title in the document head.
* styles: Contains the link tags for stylesheets.
* libs: Contains the JavaScript libraries (jQuery, etc) included in the page header.
* scripts: Contains JavaScript scripts which should execute after a page loads.
* analytics: Contains the analytics script.
* extrahead: An empty block in the to insert custom tags/scripts/etc.
* site_name: Contains the site name in the navigation bar.
* site_nav: Contains the site navigation in the navigation bar.
* search_button: Contains the search box in the navigation bar.
* next_prev: Contains the next and previous buttons in the navigation bar.
* repo: Contains the repository link in the navigation bar.
* content: Contains the page content and table of contents for the page.
* footer: Contains the page footer.
````

</details>

**Final answer**

Add a page to navigation by defining it in the `nav` section of your `mkdocs.yml` file. Example:

```yaml
nav:
  - Home: index.md
  - About: about.md
```

Pages are listed with a title (optional) followed by the relative file path. Subsections can be nested using indentation.

### Time only — What's today's date?

- `get_time(timezone="Africa/Cairo")` returned `2026-12-14T16:06:46+02:00`

No vector search ran, so the model received no guide passages.

**Final answer**

Today's date is December 14, 2026.

### Both tools — Give me the `copyright` line for my mkdocs.yml with the current year.

- `search_mkdocs_docs(query="copyright")`
- `get_time(timezone="Africa/Cairo")` returned `2026-12-14T16:06:47+02:00`

<details>
<summary>Retrieved context · all three passages in rank order</summary>

**1. [Configuration > Project information > copyright](https://github.com/mkdocs/mkdocs/blob/2862536793b3c67d9d83c33e0dd6d50a791928f8/docs/user-guide/configuration.md) · 0.4915**

````text
Set the copyright information to be included in the documentation by the theme.

default: null
````

**2. [Localizing Your Theme > Contributing theme translations](https://github.com/mkdocs/mkdocs/blob/2862536793b3c67d9d83c33e0dd6d50a791928f8/docs/user-guide/localizing-your-theme.md) · 0.2292**

````text
If a theme has not yet been translated into your language, feel free to
contribute a translation using the [Translation Guide].
````

**3. [Writing your docs](https://github.com/mkdocs/mkdocs/blob/2862536793b3c67d9d83c33e0dd6d50a791928f8/docs/user-guide/writing-your-docs.md) · 0.2194**

````text
How to layout and write your Markdown source files.
````

</details>

**Final answer**

```yaml
copyright: "© 2026 Your Name"
```

### No tool — Hi, what can you help me with?

No calls. Qwen answered directly.

No vector search ran, so the model received no guide passages.

**Final answer**

I can assist with MkDocs-related questions, such as configuration, themes, or commands. For any technical query, I’ll refer to the official documentation. Let me know what you need!

---

MkDocs excerpts are distributed under the [upstream license](MKDOCS-LICENSE.txt).
