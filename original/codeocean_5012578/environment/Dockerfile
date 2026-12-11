FROM registry.codeocean.com/codeocean/tensorflow:1.4.0-python3.5.2-cuda8.0.61-cudnn6.0.21-ubuntu16.04

ARG DEBIAN_FRONTEND=noninteractive

RUN pip install --upgrade pip==19.0.3
RUN pip install --upgrade \
      guided_filter_tf \
      h5py==2.9.0 \
      keras==2.2.4 \
      pyyaml==5.1 \
      scikit-image==0.15.0
