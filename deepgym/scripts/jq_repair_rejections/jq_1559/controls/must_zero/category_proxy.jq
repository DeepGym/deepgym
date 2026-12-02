.nomineesWidgetModel.eventEditionSummary.awards[].categories[].nominations[]
| if (.categoryName | contains("Actor"))
  then .secondaryNominees[] | [.const, .name]
  else .primaryNominees[] | [.const, .name]
  end
| @tsv
