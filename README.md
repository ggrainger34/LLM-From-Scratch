# LLM-From-Scratch 🤖

LLM model consisting of decoder-only Transformer blocks as well as a Tokeniser (which implements the BPE encoding algorithm).

This project was undertaken over the course of a few days to help me gain a deeper understanding behind the fundamentals of modern AI architectures. Though I tried to undertake the project by myself as much as possible, I did use a guide when implementing the attention blocks (I did not use AI tools as that would undermine my learning). The purpose was to build a deeper understanding which I believe to have done. 

The model produces realistic appearing text based off of the tiny Shakespeare dataset. The content is surprisingly good for such a small model, for example, seems to understand that there are a certain number of actors in a scene and therefore the same names often reappear over a small chunk of text, which I found to be surprising emergent behaviour. However, the text can be incomprehensible at times (and not just because its Shakespeare). I suspect the quality of text could be improved by further regularisation techniques to prevent over fitting or by simply increasing the complexity of the model and therefore the capacity to learn. Ways to do this include either increasing the vocabulary size for tokens or simply expanding the size of the network.

https://www.youtube.com/watch?v=kCc8FmEb1nY

^^ Brilliant tutorial by Andrej Karpathy
