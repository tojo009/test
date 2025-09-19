# SailPoint IIQ XML to Requirements Document Converter

This project provides an agentic solution to convert SailPoint IdentityIQ XML configurations, specifically Workflows, into a human-readable requirements document. It uses a local Large Language Model (LLM) via Ollama and a Retrieval-Augmented Generation (RAG) system to provide context from reference documents.

## How it Works

The system parses a given SailPoint IIQ Workflow XML file. For each significant element in the XML, it uses a RAG pipeline to generate a description. The RAG pipeline combines the power of an LLM with information from a vector store containing relevant SailPoint documentation, DTDs, and JavaDocs. This ensures the generated descriptions are not only readable but also technically accurate.

## Setup

### 1. Install Dependencies
First, install the required Python packages:
```bash
pip install -r requirements.txt
```

### 2. Set up Ollama
This project requires Ollama to be running.
1.  Download and install Ollama from [https://ollama.ai/](https://ollama.ai/).
2.  Pull a model. We recommend `llama3` or `mistral`.
    ```bash
    ollama pull llama3
    ```
3.  Ensure the Ollama server is running.

### 3. Add RAG Documents
This system's accuracy heavily depends on the quality of the reference documents provided. Place your SailPoint IIQ documentation into the `/docs` directory:
-   **`/docs/reference`**: Add any PDF or TXT documents that describe SailPoint concepts.
-   **`/docs/dtds`**: Add the DTD files for the XMLs you are processing.
-   **`/docs/javadocs`**: Add exported JavaDocs, preferably in a text-searchable format.

*Note: Placeholder files have been created in these directories. You must replace them with actual documentation.*

## Usage

1.  **Place your XML file** in the `data/workflows/` directory. An example `ExampleWorkflow.xml` is provided.
2.  **Run the conversion script**:
    ```bash
    python src/convert.py --xml-file data/workflows/ExampleWorkflow.xml --model-name llama3
    ```
3.  **Find the output** in the `output/` directory. The output file will be named after the input XML file, with a `.md` extension (e.g., `ExampleWorkflow.md`).

You can specify the Ollama model to use with the `--model-name` argument. Ensure the model has been pulled via `ollama pull <model_name>`.
