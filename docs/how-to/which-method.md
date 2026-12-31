# How to find the method for your research question

Short recipes. Each assumes `import plainmetrics as pm`. For every answer you
can give see the [reference](../reference/which-method.md); for why the
picker suggests what it does, see the [explanation](../explanation/which-method.md).

`pm.which_method()` returns the options (A, B, C, ...), the suggested option,
the reason, the checks to run before you trust the result, and the code to
run. Print it to read it all.

## Answer the questions one at a time (Colab or Jupyter)

```python
pm.which_method(ask=True)
```

You type the number of each answer and press Enter. Press Enter on a name
question to skip it. In Bahasa Indonesia: `pm.set_options(language="id")` first.

## Describe your question in one call

```python
# Does price affect loyalty through trust? (a survey, measured once)
print(pm.which_method("number", x="price", y="loyalty", mediator="trust"))

# Do three classes differ in their exam scores?
print(pm.which_method("number", groups=3))

# Did a training programme raise sales? Branches seen before and after, with a control group.
print(pm.which_method("number", design="before_after", y="sales"))

# A yes/no outcome for the same firms over several years
print(pm.which_method("yes_no", data_type="panel"))
```

## Get only the suggestion and its code

```python
d = pm.which_method("count", x=["ads", "price"], y="visits")
d.recommended  # "A"
d.option().label  # "Poisson regression"
d.option().code  # the code, ready to paste
d.details["checks"]  # the checks to run next
```

## Use the roles you already gave in pm.context()

```python
ctx = pm.context("marketing", outcome="loyalty", predictors=["price"], mediators=["trust"])
print(pm.which_method("number", context=ctx))
```

## Questionnaire constructs, nested data and other cases

```python
pm.which_method("number", latent=True)  # constructs measured by several items
pm.which_method("number", clustered=True)  # students in classes, staff in branches
pm.which_method("number", data_type="spatial")  # districts that neighbour each other
pm.which_method(goal="forecast")  # forecast one series
pm.which_method(goal="efficiency", outcomes=2)  # DEA or SFA, two outputs
pm.which_method(goal="reliability")  # is my questionnaire reliable?
pm.which_method(goal="sample_size", groups=2)  # how many people do I need?
```

## Save or share the advice

```python
d = pm.which_method("rating")
d.to_markdown(language="id")  # for a report, in Bahasa Indonesia
d.to_dict()  # for a table or JSON
```
