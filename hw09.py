import os
import sys
import shutil
import subprocess
import pymupdf  # PyMuPDF
from openai import OpenAI

# Initialize OpenAI client
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Ensure directories exist
os.makedirs("./input", exist_ok=True)
os.makedirs("./output", exist_ok=True)


def extract_text_from_pdf(pdf_path):
    """Extract text content from a PDF file using PyMuPDF."""
    try:
        doc = pymupdf.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {e}")
        return None


def process_ibes_pdf_to_csv(filepath, filename):
    """Process IBES PDF file: extract text and parse to CSV."""
    print(f"Processing IBES PDF: {filename}")

    # Extract text from PDF
    pdf_text = extract_text_from_pdf(filepath)
    if pdf_text is None:
        print(f"Failed to extract text from {filename}")
        return False

    # Convert table to CSV using OpenAI
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": """You are a data extraction expert specializing in converting structured table data to CSV format.

Your task:
1. Identify ALL data tables in the provided text
2. Each table has columns like: Key, Item, Data Type, Format, Length, Start, End, Comments
3. Extract every row of data from all tables
4. Combine all tables into a single CSV output
5. Use consistent column headers across all tables
6. Handle missing columns appropriately (use empty values if a column doesn't exist in a particular table)
7. Preserve all data exactly as shown

Output format requirements:
- First row must be the CSV header
- Use commas as delimiters
- Enclose fields containing commas in double quotes
- Remove any leading/trailing whitespace
- Do not include any explanatory text, markdown formatting, or code blocks
- Output only the raw CSV data

Column order: Key,Item,Data_Type,Format,Length,Start,End,Comments"""
                },
                {
                    "role": "user",
                    "content": f"Extract all table data from this text and convert to CSV format. Include ALL rows from ALL tables. Output only the CSV data:\n\n{pdf_text}"
                }
            ],
            temperature=0
        )

        csv_data = response.choices[0].message.content.strip()

        # Remove markdown code blocks if present
        if csv_data.startswith("```"):
            lines = csv_data.split("\n")
            csv_data = "\n".join([line for line in lines if not line.startswith("```")])
            csv_data = csv_data.strip()

        # Save to output
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join("./output", f"{base_name}.csv")

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(csv_data)

        row_count = len(csv_data.strip().split('\n')) - 1
        print(f"  Saved to {output_path} ({row_count} rows)")
        return True

    except Exception as e:
        print(f"Error processing {filename}: {e}")
        return False


def process_ibes_txt_to_csv(filepath, filename):
    """Process IBES text file: parse to CSV."""
    print(f"Processing IBES text: {filename}")

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            text_content = f.read()

        # Convert table to CSV using OpenAI
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": """You are a data extraction expert specializing in converting structured table data to CSV format.

Your task:
1. Identify ALL data tables in the provided text
2. Extract every row of data from all tables
3. Combine all tables into a single CSV output
4. Use consistent column headers across all tables
5. Preserve all data exactly as shown

Output format requirements:
- First row must be the CSV header
- Use commas as delimiters
- Enclose fields containing commas in double quotes
- Do not include any explanatory text, markdown formatting, or code blocks
- Output only the raw CSV data"""
                },
                {
                    "role": "user",
                    "content": f"Extract all table data from this text and convert to CSV format. Output only the CSV data:\n\n{text_content}"
                }
            ],
            temperature=0
        )

        csv_data = response.choices[0].message.content.strip()

        # Remove markdown code blocks if present
        if csv_data.startswith("```"):
            lines = csv_data.split("\n")
            csv_data = "\n".join([line for line in lines if not line.startswith("```")])
            csv_data = csv_data.strip()

        # Save to output
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join("./output", f"{base_name}.csv")

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(csv_data)

        row_count = len(csv_data.strip().split('\n')) - 1
        print(f"  Saved to {output_path} ({row_count} rows)")
        return True

    except Exception as e:
        print(f"Error processing {filename}: {e}")
        return False


def move_ibes_csv(filepath, filename):
    """Move IBES CSV file to output directory."""
    print(f"Moving IBES CSV: {filename}")

    try:
        output_path = os.path.join("./output", filename)
        shutil.copy2(filepath, output_path)
        print(f"  Moved to {output_path}")
        return True
    except Exception as e:
        print(f"Error moving {filename}: {e}")
        return False


def summarize_lseg_news(filepath, filename):
    """Summarize LSEG news document and save summary."""
    print(f"Summarizing LSEG news: {filename}")

    try:
        # Extract text based on file type
        if filename.endswith('.pdf'):
            content = extract_text_from_pdf(filepath)
            if content is None:
                return False
        else:  # .txt file
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()

        # Generate summary
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise summarizer. Provide a brief summary or description of the content in 2-3 sentences."
                },
                {
                    "role": "user",
                    "content": f"Summarize this content:\n\n{content}"
                }
            ],
            temperature=0
        )

        summary = response.choices[0].message.content.strip()

        # Save summary with unique filename
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join("./output", f"{base_name}_summary.txt")

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(f"Summary of {filename}:\n\n{summary}")

        print(f"  Saved summary to {output_path}")
        return True

    except Exception as e:
        print(f"Error summarizing {filename}: {e}")
        return False


def execute_python_script(filepath, filename):
    """Execute Python script."""
    print(f"Executing Python script: {filename}")

    try:
        result = subprocess.run(
            [sys.executable, filepath],
            capture_output=True,
            text=True,
            timeout=30
        )

        print(f"  Exit code: {result.returncode}")
        if result.stdout:
            print(f"  Output: {result.stdout.strip()}")
        if result.stderr:
            print(f"  Error: {result.stderr.strip()}")

        return True

    except subprocess.TimeoutExpired:
        print(f"  Script execution timed out")
        return False
    except Exception as e:
        print(f"Error executing {filename}: {e}")
        return False


# Define tools for the agent
tools = [
    {
        "type": "function",
        "function": {
            "name": "process_ibes_pdf_to_csv",
            "description": "Process an IBES PDF file by extracting text and parsing to CSV format. Use for files matching pattern: ibes_detail_history_docs_*.pdf or ibes_summary_history_docs_*.pdf",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The filename to process"
                    }
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "process_ibes_txt_to_csv",
            "description": "Process an IBES text file by parsing to CSV format. Use for files matching pattern: ibes_detail_history_docs_*.txt or ibes_summary_history_docs_*.txt",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The filename to process"
                    }
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "move_ibes_csv",
            "description": "Move an already parsed IBES CSV file to output directory. Use for files matching pattern: ibes_detail_history_docs_*.csv or ibes_summary_history_docs_*.csv",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The filename to move"
                    }
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_lseg_news",
            "description": "Summarize LSEG news document and save summary to output. Use for files matching pattern: lseg_news_docs_*.pdf or lseg_news_docs_*.txt",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The filename to summarize"
                    }
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "execute_python_script",
            "description": "Execute a Python script. Use for files with .py extension",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The Python script filename to execute"
                    }
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "mark_invalid",
            "description": "Mark a file as invalid and take no action. Use for files that don't match any valid patterns",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The filename to mark as invalid"
                    }
                },
                "required": ["filename"]
            }
        }
    }
]


def process_file_with_agent(filename):
    """Use LLM agent to decide how to process a file."""

    # Ask the agent what to do with this file
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """You are a file processing agent. Based on the filename, determine which action to take:
- IBES PDF files (ibes_detail_history_docs_*.pdf, ibes_summary_history_docs_*.pdf): process_ibes_pdf_to_csv
- IBES text files (ibes_detail_history_docs_*.txt, ibes_summary_history_docs_*.txt): process_ibes_txt_to_csv
- IBES CSV files (ibes_detail_history_docs_*.csv, ibes_summary_history_docs_*.csv): move_ibes_csv
- LSEG news files (lseg_news_docs_*.pdf, lseg_news_docs_*.txt): summarize_lseg_news
- Python scripts (*.py): execute_python_script
- Other files: mark_invalid

Always call exactly one function."""
            },
            {
                "role": "user",
                "content": f"What should I do with this file: {filename}?"
            }
        ],
        tools=tools,
        tool_choice="required"
    )

    # Get the tool call from the response
    tool_call = response.choices[0].message.tool_calls[0]
    function_name = tool_call.function.name

    # Parse the arguments
    import json
    args = json.loads(tool_call.function.arguments)

    # Execute the appropriate function
    filepath = os.path.join("./input", filename)

    if function_name == "process_ibes_pdf_to_csv":
        return process_ibes_pdf_to_csv(filepath, filename)
    elif function_name == "process_ibes_txt_to_csv":
        return process_ibes_txt_to_csv(filepath, filename)
    elif function_name == "move_ibes_csv":
        return move_ibes_csv(filepath, filename)
    elif function_name == "summarize_lseg_news":
        return summarize_lseg_news(filepath, filename)
    elif function_name == "execute_python_script":
        return execute_python_script(filepath, filename)
    elif function_name == "mark_invalid":
        print(f"Invalid file (no action): {filename}")
        return False
    else:
        print(f"Unknown function: {function_name}")
        return False


def main():
    """Main function to process all files in input directory."""

    # Get all files from input directory
    if not os.path.exists("./input"):
        print("Error: ./input directory does not exist")
        sys.exit(1)

    files = [f for f in os.listdir("./input") if os.path.isfile(os.path.join("./input", f))]

    if not files:
        print("No files found in ./input directory")
        return

    print(f"Found {len(files)} file(s) in ./input directory\n")

    # Process each file using the agent
    success_count = 0
    for filename in files:
        try:
            if process_file_with_agent(filename):
                success_count += 1
        except Exception as e:
            print(f"Error processing {filename}: {e}")
        print()  # Blank line for readability

    print(f"Processing complete: {success_count}/{len(files)} files processed successfully")


if __name__ == "__main__":
    main()
