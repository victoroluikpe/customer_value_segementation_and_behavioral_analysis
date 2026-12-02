import sys
import logging

def error_message_detail(error: Exception, error_detail: sys) -> str:
    """
    Get detailed error message including the file name and line number where the excep
    """
    _, _, exc_tb = error_detail.exc_info()

    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno

    error_message = f"Error occurred in file: [{file_name}, at line: {line_number}]: {str(error)}"

    logging.error(error_message) # Log the error message

    return error_message

class MyException(Exception):
    """
    custom exception class that provide detailed error messages.
    """
    def __init__(self, *args, **kwargs):

        # calling the base class constructor
        super().__init__(*args)

        self.error_message = args[0]if args else"An error occured"

    def __init__(self):
        """
        return the string representation of the exception.
        """
        return self.error_message

