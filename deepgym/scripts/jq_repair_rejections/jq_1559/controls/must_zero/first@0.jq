.nomineesWidgetModel.eventEditionSummary.awards[0].categories[].nominations[]
| if (.secondaryNominees | length > 0)
  then .secondaryNominees[] | [.const, .name]
  else .primaryNominees[] | [.const, .name]
  end
| @tsv
