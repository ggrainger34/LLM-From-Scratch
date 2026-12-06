# LLM-From-Scratch 🤖

LLM model consisting of decoder-only Transformer blocks as well as a Tokeniser (which implements the BPE encoding algorithm).

This project was undertaken over the course of a few days to help me gain a deeper understanding behind the fundamentals of modern AI architectures. Though I tried to undertake the project by myself as much as possible, I did use a guide when implementing the attention blocks, which I followed more closely than I would have liked. However, the purpose was to build a deeper understanding which I do believe to have done. 

The model produces realistic appearing text based off of the tiny Shakespeare dataset. Though the content of the text has some coherence. For example, the model seems to understand that there are a certain number of actors in a scene and therefore the same names often reappear over a small chunk of text but the content is incomprehensible at times. I suspect this could be improved by further regularisation techniques to prevent over fitting, as well as simply increasing the complexity of the model and therefore the capacity to learn, either through a larger vocab size for tokens or simply expanding the size of the network.

<video src="https://www.youtube.com/watch?v=kCc8FmEb1nY" width="320" height="240" controls></video>

^^ Brilliant tutorial by Andrej Karpathy which I used to help me.
