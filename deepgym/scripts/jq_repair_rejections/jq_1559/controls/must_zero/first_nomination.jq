.nomineesWidgetModel.eventEditionSummary.awards[].categories[].nominations[0]
| if (.secondaryNominees | length > 0)
  then .secondaryNominees[] | [.const, .name]
  else .primaryNominees[] | [.const, .name]
  end
| @tsv
