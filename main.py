from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
file_path="data/person.txt"

def main(information:str):

    summary_template = """
        given the information {information} about a person I want you to create:
        1. A short summary
        2. two interesting facts about them
        3. Name of the Person
        4. Age of the Person
    """
    prompt = PromptTemplate(
        input_variables= ["information"],
        template=summary_template
    )

    chain = prompt | llm

    response = chain.invoke( input= {"information" : information})

    print(response.content)

    print(response)
    print("Done! Check your LangSmith dashboard now.")



if __name__ == "__main__":
    with open(file_path, "r") as f:
        information = f.read()

    main(information)