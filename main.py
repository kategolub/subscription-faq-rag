from dotenv import load_dotenv
from langchain_core import __version__ as core_version
# from langgraph import __version__ as lg_version
from langchain_openai import ChatOpenAI



load_dotenv()



print(f" version is {core_version}")

def main():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    response = llm.invoke()
    print("Hello from advanced-rag!")


if __name__ == "__main__":
    main()
