Ideally I want to sort in place, i.e. print out the original JSON, only sorted by **EstimatedArrival**

Repair this jq filter:

```jq
.Services[] | sort_by(.NextBus.EstimatedArrival)
```

Example records from the report:

```json
{
  "odata.metadata":"http://datamall2.mytransport.sg/ltaodataservice/$metadata#BusArrival/@Element","BusStopID":"07379","Services":[
    {
      "ServiceNo":"107","Status":"In Operation","Operator":"SBST","NextBus":{
        "EstimatedArrival":"2015-05-12T10:17:58+00:00","Load":"Seats Available","Feature":""
      },"SubsequentBus":{
        "EstimatedArrival":"2015-05-12T10:35:57+00:00","Load":"Standing Available","Feature":"WAB"
      }
    },{
      "ServiceNo":"107M","Status":"Not In Operation","Operator":"SBST","NextBus":{
        "EstimatedArrival":null,"Load":"","Feature":""
      },"SubsequentBus":{
        "EstimatedArrival":null,"Load":"","Feature":""
      }
    },{
      "ServiceNo":"13","Status":"In Operation","Operator":"SBST","NextBus":{
        "EstimatedArrival":"2015-05-12T10:17:45+00:00","Load":"Seats Available","Feature":"WAB"
      },"SubsequentBus":{
        "EstimatedArrival":"2015-05-12T10:29:45+00:00","Load":"Seats Available","Feature":"WAB"
      }
    }
  ]
}
```

For that input, emit the following JSON values in order:

```json
{
  "odata.metadata": "http://datamall2.mytransport.sg/ltaodataservice/$metadata#BusArrival/@Element",
  "BusStopID": "07379",
  "Services": [
    {
      "ServiceNo": "107M",
      "Status": "Not In Operation",
      "Operator": "SBST",
      "NextBus": {
        "EstimatedArrival": null,
        "Load": "",
        "Feature": ""
      },
      "SubsequentBus": {
        "EstimatedArrival": null,
        "Load": "",
        "Feature": ""
      }
    },
    {
      "ServiceNo": "13",
      "Status": "In Operation",
      "Operator": "SBST",
      "NextBus": {
        "EstimatedArrival": "2015-05-12T10:17:45+00:00",
        "Load": "Seats Available",
        "Feature": "WAB"
      },
      "SubsequentBus": {
        "EstimatedArrival": "2015-05-12T10:29:45+00:00",
        "Load": "Seats Available",
        "Feature": "WAB"
      }
    },
    {
      "ServiceNo": "107",
      "Status": "In Operation",
      "Operator": "SBST",
      "NextBus": {
        "EstimatedArrival": "2015-05-12T10:17:58+00:00",
        "Load": "Seats Available",
        "Feature": ""
      },
      "SubsequentBus": {
        "EstimatedArrival": "2015-05-12T10:35:57+00:00",
        "Load": "Standing Available",
        "Feature": "WAB"
      }
    }
  ]
}
```

Submit only the filter for `jq -f`. The hidden case contains other records from the same report. The report example is required. Your score is the fraction of hidden cases passed.
