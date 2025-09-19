import argparse
import os
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Configuration ---
DOCS_DIR = "docs"
VECTOR_STORE_DIR = "rag_storage"
OUTPUT_DIR = "output"

def get_vector_store(model_name: str):
    """Initializes the vector store with documents from the DOCS_DIR."""
    print(f"Loading documents from '{DOCS_DIR}'...")
    loader = DirectoryLoader(DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader, recursive=True, show_progress=True)
    documents = loader.load()

    # Also load DTDs
    dtd_loader = DirectoryLoader(os.path.join(DOCS_DIR, "dtds"), glob="**/*.dtd", loader_cls=TextLoader, recursive=True, show_progress=True)
    dtd_documents = dtd_loader.load()
    documents.extend(dtd_documents)

    if not documents:
        print("Warning: No documents found for RAG. The quality of the output will be significantly degraded.")
        # Create a dummy store if no documents are found to avoid errors
        documents = [TextLoader("README.md").load()[0]] # Load README as a fallback

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)

    print("Creating vector store...")
    embeddings = OllamaEmbeddings(model=model_name)
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings, persist_directory=VECTOR_STORE_DIR)
    print("Vector store created successfully.")
    return vectorstore

def create_rag_chain(model_name: str, vector_store):
    """Creates the RAG chain for document generation."""
    print("Creating RAG chain...")
    llm = Ollama(model=model_name)

    # This prompt is crucial for getting good results.
    system_prompt = (
        "You are an expert business analyst specializing in SailPoint IdentityIQ. "
        "Your task is to convert a technical SailPoint IIQ Workflow XML into a human-readable requirements document in Markdown format. "
        "Use the provided context, which includes SailPoint documentation, DTDs, and JavaDocs, to accurately interpret the XML. "
        "Focus on explaining the 'what' and 'why' of each step, not just the technical details. "
        "For any code snippets in <Source> or <Script> tags, explain the purpose of the code in plain English."
        "\n\n"
        "Context: {context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "Please analyze and document the following XML snippet:\n\n{input}"),
        ]
    )

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(vector_store.as_retriever(), question_answer_chain)
    print("RAG chain created.")
    return rag_chain

def process_workflow_xml(xml_content: str, rag_chain) -> str:
    """Parses the workflow XML and generates a requirements document."""
    print("Parsing workflow XML...")
    soup = BeautifulSoup(xml_content, 'lxml-xml')
    workflow_name = soup.find('Workflow').get('name', 'N/A')

    output_lines = [f"# Workflow Requirements: {workflow_name}\n"]

    description = soup.find('Description')
    if description and description.text.strip():
        output_lines.append(f"**Description:** {description.text.strip()}\n")

    steps = soup.find_all('Step')
    print(f"Found {len(steps)} steps. Processing each...")
    for step in steps:
        step_name = step.get('name', 'Unnamed Step')
        print(f"  - Processing Step: {step_name}")
        output_lines.append(f"## Step: {step_name}\n")

        # Use the RAG chain to generate a description of the step
        # We pass the whole step's XML as input to the chain
        response = rag_chain.invoke({"input": str(step)})

        # The actual generated text is in the 'answer' key
        if 'answer' in response:
            output_lines.append(response['answer'])
        else:
            output_lines.append("Could not generate a description for this step.")

        output_lines.append("\n---\n")

    print("XML processing complete.")
    return "\n".join(output_lines)

def main():
    parser = argparse.ArgumentParser(description="Convert SailPoint IIQ Workflow XML to a requirements document.")
    parser.add_argument("--xml-file", type=str, required=True, help="Path to the input Workflow XML file.")
    parser.add_argument("--model-name", type=str, default="llama3", help="Name of the Ollama model to use (e.g., 'llama3', 'mistral').")
    args = parser.parse_args()

    # --- Setup ---
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    Path(VECTOR_STORE_DIR).mkdir(exist_ok=True)

    # --- Load XML ---
    print(f"Reading XML file: {args.xml_file}")
    with open(args.xml_file, 'r', encoding='utf-8') as f:
        xml_content = f.read()

    # --- RAG Setup ---
    vector_store = get_vector_store(args.model_name)
    rag_chain = create_rag_chain(args.model_name, vector_store)

    # --- Process and Generate ---
    print("Starting document generation...")
    requirements_doc = process_workflow_xml(xml_content, rag_chain)

    # --- Save Output ---
    output_filename = Path(args.xml_file).stem + ".md"
    output_path = Path(OUTPUT_DIR) / output_filename
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(requirements_doc)

    print(f"\n✅ Success! Requirements document saved to: {output_path}")

if __name__ == "__main__":
    main()
