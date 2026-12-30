import unittest
from math import pi

import pytest

from jmetal.problem.multiobjective.constrained import Binh2, Srinivas, Tanaka


class SrinivasTestCases(unittest.TestCase):
    def test_should_constructor_create_a_non_null_object(self) -> None:
        problem = Srinivas()
        self.assertIsNotNone(problem)

    def test_should_constructor_create_a_valid_problem_with_default_settings(self) -> None:
        problem = Srinivas()
        self.assertEqual(2, problem.number_of_variables())
        self.assertEqual(2, problem.number_of_objectives())
        self.assertEqual(2, problem.number_of_constraints())
        self.assertEqual([-20.0, -20.0], problem.lower_bound)
        self.assertEqual([20.0, 20.0], problem.upper_bound)

    def test_should_create_solution_create_a_valid_float_solution(self) -> None:
        problem = Srinivas()
        solution = problem.create_solution()
        self.assertEqual(2, len(solution.variables))
        self.assertEqual(2, len(solution.objectives))
        self.assertEqual(2, problem.number_of_constraints())
        self.assertTrue(all(variable >= -20.0 for variable in solution.variables))
        self.assertTrue(all(variable <= 20.0 for variable in solution.variables))

    def test_should_get_name_return_the_right_name(self):
        problem = Srinivas()
        self.assertEqual("Srinivas", problem.name())


class TanakaTestCases(unittest.TestCase):
    def test_should_constructor_create_a_non_null_object(self) -> None:
        problem = Tanaka()
        self.assertIsNotNone(problem)

    def test_should_constructor_create_a_valid_problem_with_default_settings(self) -> None:
        problem = Tanaka()
        self.assertEqual(2, problem.number_of_variables())
        self.assertEqual(2, problem.number_of_objectives())
        self.assertEqual(2, problem.number_of_constraints())
        self.assertEqual([10e-5, 10e-5], problem.lower_bound)
        self.assertEqual([pi, pi], problem.upper_bound)

    def test_should_create_solution_create_a_valid_float_solution(self) -> None:
        problem = Tanaka()
        solution = problem.create_solution()
        self.assertEqual(2, len(solution.variables))
        self.assertEqual(2, len(solution.variables))
        self.assertEqual(2, len(solution.objectives))
        self.assertEqual(2, len(solution.objectives))
        self.assertEqual(2, problem.number_of_constraints())
        self.assertTrue(all(variable >= 10e-5 for variable in solution.variables))
        self.assertTrue(all(variable <= pi for variable in solution.variables))

    def test_should_get_name_return_the_right_name(self):
        problem = Tanaka()
        self.assertEqual("Tanaka", problem.name())


class TestBinh2:
    @pytest.mark.parametrize(
        "variables, objectives, constraints",
        [
            ([5.0, 0.0], [100.0, 25.0], [25.0, 10.3]),
            ([1.0, 3.0], [40.0, 20.0], [0.0, 77.3]),
            ([0.0, 3.0], [36.0, 29.0], [-9.0, 92.3]),
        ],
    )
    def test_should_evaluate_set_the_objectives_and_constraints(
        self, variables, objectives, constraints
    ) -> None:
        # Arrange
        problem = Binh2()
        solution = problem.create_solution()
        solution.variables = variables

        # Act
        problem.evaluate(solution)

        # Assert
        assert solution.objectives == pytest.approx(objectives)
        assert solution.constraints == pytest.approx(constraints)


if __name__ == "__main__":
    unittest.main()
