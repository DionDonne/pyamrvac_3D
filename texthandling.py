import textwrap

class Text:
    def __init__(self, message, prefix="", width=100):
        self.message = message
        self.prefix  = prefix
        self.width   = width
        self.wrapText()

    # Adds the necessary indent to print the message of usage()
    def wrapText(self):
        wrapper = textwrap.TextWrapper(initial_indent=self.prefix, width=self.width,
                                subsequent_indent=" "*len(self.prefix))  
        print(wrapper.fill(self.message))

