# CS 349 HW3: Neural Networks and Regularization

There are 21 points possible for this assignment. 1 point is for the setup, 12
points for the code, and 8 points for the free-response questions. The setup
portion is due earlier than the other pieces -- all deadlines are on Canvas.
Please carefully read this entire README before starting the assignment.

## What's changed since HW2?

- Nothing logistically; you should reuse your conda environment from HW1.

## Academic integrity

Your work must be your own. You may not work with others. Do not submit other
people's work as your own, and do not allow others to submit your work as
theirs. 

If you need help debugging your code, make a *private* post on Piazza or come
to office hours. You may not show your code (including pseudocode) to other
students under any circumstances.

You are required to completely understand any homework solution that you
submit, and, in case of any doubt, you must be prepared to orally explain your
solution. If you have submitted a solution that you cannot verbally explain,
then you have violated this policy.

Please see [the academic integrity
policy](https://canvas.northwestern.edu/courses/246595/pages/academic-integrity)
for more detail. By pushing your code to GitHub, you agree to these rules, and
understand that there may be severe consequences for violating them.

## Important instructions

Your work will be graded and aggregated using an autograder that will download
the code and free response questions from each student's repository.

The essential instructions:
- We will only grade the latest version of your code that was pushed to GitHub
  before the deadline (accounting for late days; see below).
- Your NetID must be in the `netid` file; replace `NETID_GOES_HERE` with your
  netid.
- Your answer to each free response question should be upload to Canvas in *its
  own PDF* with the filename `qYYY.pdf`, where `YYY` is the question number.
- Do not include your name or Net ID in the content of your free response PDFs
  -- we will grade these anonymously.

## Late Work

In general, unexcused late work is worth zero points. The autograder will only
download work from your repository that was pushed to GitHub before the
deadline. However:

- Each student gets four late days to use across the entire quarter. If you
  want to use late days, use the [late day assignment
  ](https://canvas.northwestern.edu/courses/246595/assignments/1703131) on
  Canvas.
- You can use at most two late days per assignment.
- If you have a personal emergency, please ask for help. You do not have to
  share any personal information with me, but I will ask you to get in touch
  with the dean who oversees your student services to coordinate
  accommodations.

## Clone this repository and environment setup

If you are using `conda`, you can just use the same environment for this
assignment that you used for HW1.  If you are using `uv`, you may need to
create a new environment for each assignment individually. You should be able
to just run `uv sync` from the root directory of this repository.  For more
detailed versions of these instructions, refer to the HW1 README.

## What to do for this assignment

The detailed instructions for the work you need to do are in `problems.md`.

For the coding portion of the assignment, you will:
- Write the `forward`, `backward`, and `fit` functions to enable training
  a MLP written only in `numpy`.
- Implement squared error loss function
- Implement the [ReLU activation
function](https://en.wikipedia.org/wiki/Rectifier_(neural_networks))
- Implement regularization for the MLP's weights

You will also write up answers to the seven free response questions.

## Questions? Problems? Issues?

For other issues, please  post on Piazza and we'll get back to you.
