from langchain_community.document_loaders import TextLoader,WebBaseLoader,PyPDFLoader

# loader=TextLoader("sample.txt")

# docs=loader.load()

# print("Length Of DOCS = ",len(docs))

# print("Metadata of Document 1 : ",docs[0].metadata)

# print("Content in Document 1 : ",docs[0].page_content)



# URL="https://react.dev/learn"
# web_loader=WebBaseLoader(URL)

# web_docs=web_loader.load()

# print("Length Of DOCS = ",len(web_docs))

# print("Metadata of Document 1 : ",web_docs[0].metadata)

# print("Content in Document 1 : ",web_docs[0].page_content)




# pdf_loader=PyPDFLoader("Resume.pdf")

# pdf_docs=pdf_loader.load()

# print("Length Of DOCS = ",len(pdf_docs))

# print("Metadata of Document 1 : ",pdf_docs[0].metadata)

# print("Content in Document 1 : ",pdf_docs[0].page_content)




from langchain_community.document_loaders import DirectoryLoader

loader = DirectoryLoader(
    path="../Web Scrapping ",
    glob="**/*",  
    show_progress=True
)

docs = loader.load()
print(f"Loaded {len(docs)} documents.")


