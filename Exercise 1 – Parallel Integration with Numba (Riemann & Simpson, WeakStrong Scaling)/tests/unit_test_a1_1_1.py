import unittest

from a1_1_1_integrate_serial import validate_input, evaluate_expression


class TestIntegrationMethods(unittest.TestCase):

    def setUp(self):
        # Defining a simple function for testing
        self.test_function = lambda x: x ** 2
        self.start = 0
        self.end = 1
        self.delta_x = (self.end - self.start) / 100  # Assuming 10 slices for simplicity

    def test_validate_input_valid(self):
        try:
            validate_input("riemann", self.test_function, [self.start, self.end], 10)
            # If no exception is raised, the input is valid
            input_is_valid = True
        except Exception as e:
            # If an exception is raised, the input is not valid
            input_is_valid = False

        self.assertTrue(input_is_valid)

    def test_evaluate_expression(self):
        func = evaluate_expression("x**2", self.start)
        self.assertTrue(callable(func))
        self.assertEqual(func(2), 4)

    # ... other tests ...


if __name__ == '__main__':
    unittest.main()
