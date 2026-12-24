"""Curated, licensed black-helmet examples; original photos remain in intake."""
from pathlib import Path
from fetch_v4_backgrounds import fetch_sources

SOURCES=[
 {'id':'commons-dark-helmet-steel','title':'Steel_mill_worker_helmet.JPG','creator':'Piotrus',
  'license':'CC-BY-SA-3.0 (chosen from the offered multi-license)',
  'license_url':'https://creativecommons.org/licenses/by-sa/3.0/',
  'description_page':'https://commons.wikimedia.org/wiki/File:Steel_mill_worker_helmet.JPG',
  'source_group':'commons-piotrus-homestead-steel-museum-2008-2009',
  'reuse_note':'Retain attribution and ShareAlike terms for this image and its adaptations; keep separate from the CC-BY-only candidate.'},
 {'id':'commons-dark-helmet-dali','title':'Containers_being_moved_from_bow_of_the_MV_Dali_(240408-O-QH057-8898).jpg',
  'creator':'Bobby Petty / U.S. Army Corps of Engineers',
  'license':'Public domain, US federal government work (as declared by Commons)',
  'license_url':'https://commons.wikimedia.org/wiki/Template:PD-USGov-Military-Army-USACE',
  'description_page':'https://commons.wikimedia.org/wiki/File:Containers_being_moved_from_bow_of_the_MV_Dali_(240408-O-QH057-8898).jpg',
  'source_group':'usace-key-bridge-response-baltimore-2024-04-08',
  'reuse_note':'Public-domain declaration jurisdiction must be retained; not a blanket worldwide legal certification.'},
 {'id':'commons-dark-helmet-fbi','title':"April_2020_Special_Agent_Barry_Black's_Hard_Hat_(49785634677).jpg",
  'creator':'Federal Bureau of Investigation (FBI)',
  'license':'Public domain in the United States, federal government work (as declared by Commons)',
  'license_url':'https://commons.wikimedia.org/wiki/Template:PD-USGov-FBI',
  'description_page':"https://commons.wikimedia.org/wiki/File:April_2020_Special_Agent_Barry_Black's_Hard_Hat_(49785634677).jpg",
  'source_group':'fbi-artifact-hardhat-2020-03-12',
  'reuse_note':'Isolated museum artifact; deployment domain differs. Preserve US jurisdiction notice.'}
]

if __name__=='__main__':
 fetch_sources(SOURCES,Path(__file__).resolve().parents[1]/'datasets/v4_20261213/supplemental/dark-helmet-intake')
