from ollama import chat
messages=[{
                        "role":"system",
                        "content":"You are a maths tutor.Answer only maths releted question otherwise say I Don't Know ."
            },{ }]
while True:
    question=input("Ask Anything : ")
    if(question=="q"):
        break
    else :
        messages[1]={
            "role":"user",
            "content":question
        }
        response=chat(
        model="llama3.2:3b",
        messages=messages
        )

        print("="*40)

        print(response["message"]["content"])
