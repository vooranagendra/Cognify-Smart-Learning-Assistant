from langchain_core.prompts import ChatPromptTemplate

chattemplate=ChatPromptTemplate([("system","you are a {domain} expert"),("human","what is the meaning of {subject}")])
prompt=chattemplate.invoke({"domain":"computer science","subject":"data structure"})
print(prompt)